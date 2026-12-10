"""자율주차 실험실 v2 · 가상 자이로, EKF-SLAM, 저속 ADAS

실행: python -m streamlit run app.py
차량 운동·경로 계획·제어 계산과 책 관련 주석은 parking_core.py에 있다.
이 파일은 실험 조건 입력, 센서/추정 상태 비교, 주행 재생과 CSV 저장을 담당한다.
app.py와 parking_core.py, requirements.txt를 같은 버전으로 함께 교체한다.
"""

from __future__ import annotations

import bisect
import csv
import io
import math
import threading
import time
from dataclasses import asdict, replace

import streamlit as st
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

from parking_core import Config, SimResult, simulate, vehicle_corners


st.set_page_config(
    page_title="자율주차 실험실 · 센서와 SLAM", page_icon="🚗", layout="wide"
)

# 이전 버전의 결과 객체가 남은 채 앱만 재실행되는 경우를 처리한다.
if st.session_state.get("model_version") != 2:
    for key in ["result", "active_config", "experiment_rows", "experiment_config",
                "localization_comparison", "frame", "playing", "seek_frame"]:
        st.session_state.pop(key, None)
    st.session_state.model_version = 2

# 디자인만 담당하는 고정 CSS. 시뮬레이션 계산에는 영향을 주지 않는다.
st.markdown("""
<style>
.block-container {max-width: 1280px; padding-top: 2rem;}
[data-testid="stSidebar"] {background: #f3f6fb;}
h1, h2, h3 {letter-spacing: -.035em;}
.eyebrow {color: #2563eb; font-size: .78rem; font-weight: 750;
          letter-spacing: .17em; margin-bottom: .2rem;}
.intro {color: #617189; margin-top: -.4rem; margin-bottom: 1.5rem;}
[data-testid="stMetric"] {background: #f4f7fb; border-radius: 12px;
                         padding: 12px 16px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def plot_lock():
    """여러 사용자가 동시에 접속해도 Matplotlib 렌더링이 겹치지 않게 한다."""
    return threading.RLock()


def csv_bytes(rows):
    """UTF-8 BOM을 붙여 Windows Excel에서도 한글 CSV가 잘 열리게 한다."""
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def summary_row(result: SimResult, config: Config):
    m = result.metrics
    return {
        "주차칸 폭(m)": config.slot_width,
        "출발 x(m)": config.start_x,
        "출발 y(m)": config.start_y,
        "최대 조향각(deg)": config.max_steer_deg,
        "목표 속력(m/s)": config.target_speed,
        "Kp": config.kp, "Ki": config.ki, "Kd": config.kd,
        "위치 추정": "EKF-SLAM" if config.use_slam else "자이로·휠 추측항법",
        "자이로 바이어스(deg/s)": config.gyro_bias_deg,
        "자이로 잡음 표준편차(deg/s)": config.gyro_noise_deg,
        "난수 seed": config.seed,
        "경로 탐색": "성공" if result.plan.success else "실패",
        "주차 판정": "성공" if result.success else "실패",
        "위치 오차(m)": round(m.get("position_error", 0.0), 4),
        "방향 오차(deg)": round(m.get("heading_error_deg", 0.0), 3),
        "시뮬레이션 시간(s)": round(m.get("parking_time", 0.0), 2),
        "충돌": bool(m.get("collision", False)),
        "AEB 개입": bool(m.get("aeb_triggered", False)),
        "최종 위치 추정 오차(m)": round(m.get("pose_estimation_error", 0.0), 4),
        "최종 방향 추정 오차(deg)": round(m.get("heading_estimation_error_deg", 0.0), 3),
        "추정 랜드마크 수": m.get("map_landmark_count", 0),
        "전후진 전환(회)": m.get("gear_changes", 0),
        "종료 사유": result.reason,
    }


def display_figure(fig, *, alt):
    with plot_lock():
        st.pyplot(fig, width="stretch", alt=alt)
        fig.clear()


def draw_scene(result, index):
    """뒤 차축 중심을 기준으로 회전시킨 실제 차체 형상을 그린다."""
    w = result.world
    record = result.history[index]
    fig = Figure(figsize=(10.5, 6.2), facecolor="white", layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor("#e9eef5")
    xmin, ymin, xmax, ymax = w.bounds
    sx0, sy0, sx1, sy1 = w.slot
    ax.add_patch(Rectangle((xmin, ymin), xmax-xmin, -ymin,
                           facecolor="#f7f9fc", edgecolor="none"))
    ax.axhline(0, color="#bbc7d7", linewidth=2)
    ax.axhline(3.0, color="white", linestyle=(0, (8, 7)), linewidth=1.8)
    ax.add_patch(Rectangle((sx0, sy0), sx1-sx0, sy1-sy0,
                           facecolor="#dcf5e8", edgecolor="#16a36e", linewidth=2))
    ax.text(0, sy0 + .16, "P  /  TARGET", ha="center", va="bottom",
            color="#13815a", fontsize=10, fontweight="bold")
    for obstacle in w.obstacles:
        # 돌발 장애물은 실제 출현 시점 이후 프레임에서만 표시한다.
        if obstacle.name == "unexpected obstacle" and record["t"] < w.demo_spawn_time:
            continue
        ax.add_patch(Rectangle(
            (obstacle.xmin, obstacle.ymin),
            obstacle.xmax-obstacle.xmin, obstacle.ymax-obstacle.ymin,
            facecolor="#ef6262" if obstacle.name == "unexpected obstacle" else "#71829a",
            edgecolor="#506078", linewidth=1.2, zorder=2))
    goal = vehicle_corners(w.goal.x, w.goal.y, w.goal.yaw, w.vehicle)
    ax.add_patch(Polygon(goal, closed=True, fill=False, linestyle="--",
                         edgecolor="#16a36e", linewidth=1.5))
    if result.plan.path:
        ax.plot([p.x for p in result.plan.path], [p.y for p in result.plan.path],
                color="#e49b31", linestyle="--", linewidth=2,
                label="Planned path", zorder=3)
    visited = result.history[:index+1]
    ax.plot([p["x"] for p in visited], [p["y"] for p in visited],
            color="#2563eb", linewidth=2.5, label="Actual path", zorder=4)
    ax.plot([p["x_est"] for p in visited], [p["y_est"] for p in visited],
            color="#9b4de0", linestyle=":", linewidth=2.2,
            label="Estimated path", zorder=5)
    ax.scatter([w.start.x], [w.start.y], color="#52647c", s=22, zorder=5)
    ax.text(w.start.x, w.start.y+.35, "START", fontsize=8, color="#52647c",
            ha="center")
    x, y, yaw = record["x"], record["y"], record["yaw"]
    corners = vehicle_corners(x, y, yaw, w.vehicle)
    ax.add_patch(Polygon(corners, closed=True, facecolor="#2772e8",
                         edgecolor="#1746a2", linewidth=1.7, zorder=6,
                         label="Vehicle"))
    estimated_corners = vehicle_corners(record["x_est"], record["y_est"],
                                       record["yaw_est"], w.vehicle)
    ax.add_patch(Polygon(estimated_corners, closed=True, fill=False,
                         edgecolor="#9b4de0", linestyle="--", linewidth=1.5, zorder=10))
    # 차량 내부 좌표를 세계 좌표로 변환한다. 그림의 중심과 뒤 차축을 혼동하지 않는다.
    def local(lx, ly):
        return (x+lx*math.cos(yaw)-ly*math.sin(yaw),
                y+lx*math.sin(yaw)+ly*math.cos(yaw))
    windshield = [local(a, b) for a, b in [(1.7, -.66), (2.7, -.66),
                                           (2.7, .66), (1.7, .66)]]
    ax.add_patch(Polygon(windshield, closed=True, facecolor="#b9dbff",
                         edgecolor="none", zorder=7))
    for axle in [0.0, w.vehicle.wheelbase]:
        for side in [-.78, .78]:
            wx, wy = local(axle, side)
            angle = yaw + (record["steer"] if axle else 0.0)
            ax.plot([wx-.25*math.cos(angle), wx+.25*math.cos(angle)],
                    [wy-.25*math.sin(angle), wy+.25*math.sin(angle)],
                    color="#192d4b", linewidth=4, solid_capstyle="round", zorder=8)
    ax.scatter([x], [y], color="white", s=20, zorder=9)
    ax.annotate("", xy=local(3.25, 0), xytext=local(2.75, 0),
                arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.5},
                zorder=9)
    ax.set(xlim=(xmin, xmax), ylim=(ymin-.2, ymax), xlabel="x (m)", ylabel="y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.15, color="#6a7d97")
    ax.tick_params(colors="#64748b", labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper left", framealpha=.95, fontsize=9)
    return fig


def draw_estimation(history):
    """[책 연결 04-05/04-09] 자이로 적분과 관측 보정의 결과를 비교한다."""
    fig = Figure(figsize=(10.5, 6.8), facecolor="white", layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    ts = [r["t"] for r in history]
    axes[0].plot(ts, [math.degrees(r["yaw"]) for r in history],
                 color="#2563eb", label="True heading")
    axes[0].plot(ts, [math.degrees(r["yaw_est"]) for r in history],
                 color="#9b4de0", linestyle="--", label="Estimated heading")
    axes[0].plot(ts, [math.degrees(r["gyro_yaw"]) for r in history],
                 color="#e49b31", linestyle=":", label="Gyro integration only")
    axes[0].set_ylabel("Heading (deg)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot(ts, [r["pose_error"] for r in history], color="#9b4de0")
    axes[1].set_ylabel("Pose position error (m)")
    axes[2].plot(ts, [r["range_min"] for r in history], color="#059669",
                 label="Directional range")
    axes[2].set(ylabel="Range (m)", xlabel="Simulation time (s)")
    for r in history:
        if r["aeb_active"]:
            axes[2].axvline(r["t"], color="#e05a5a", alpha=.15)
    for ax in axes:
        ax.grid(alpha=.2)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    return fig


def draw_learned_map(result):
    """최종 추정 지도만 그린다. 과거 재생 프레임에 미래 지도를 섞지 않는다."""
    fig = Figure(figsize=(9, 6), facecolor="white", layout="constrained")
    ax = fig.subplots()
    w = result.world
    true_by_id = {landmark.id: landmark for landmark in w.landmarks}
    ax.scatter([p.x for p in w.landmarks], [p.y for p in w.landmarks],
               marker="+", color="#8191a8", s=65, label="True landmarks (evaluation)")
    first = True
    for key, point in result.estimated_landmarks.items():
        ax.errorbar(point["x"], point["y"],
                    xerr=2*point["std_x"], yerr=2*point["std_y"],
                    fmt="o", color="#9b4de0", capsize=3, markersize=4,
                    label="SLAM landmarks / 2 sigma" if first else None)
        first = False
        truth = true_by_id.get(key)
        if truth is not None:
            ax.plot([truth.x, point["x"]], [truth.y, point["y"]],
                    color="#9b4de0", alpha=.35, linewidth=1)
        ax.annotate(str(key), (point["x"], point["y"]), xytext=(5, 5),
                    textcoords="offset points", fontsize=8, color="#7b36b3")
    ax.plot([r["x"] for r in result.history], [r["y"] for r in result.history],
            color="#2563eb", label="Actual path")
    ax.plot([r["x_est"] for r in result.history], [r["y_est"] for r in result.history],
            color="#9b4de0", linestyle="--", label="Estimated path")
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, loc="best")
    return fig


def draw_signals(history):
    """[책 연계 06-09] 가상 주행의 속도·조향·오차를 측정해 비교한다."""
    fig = Figure(figsize=(10.5, 6.3), facecolor="white", layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    ts = [p["t"] for p in history]
    axes[0].plot(ts, [p["v"] for p in history], color="#2563eb", label="Actual")
    axes[0].plot(ts, [p["v_ref"] for p in history], "--", color="#e49b31", label="Target")
    axes[0].set_ylabel("Speed (m/s)")
    axes[0].legend(loc="upper right")
    axes[1].plot(ts, [math.degrees(p["steer"]) for p in history], color="#7c3aed")
    axes[1].set_ylabel("Steering (deg)")
    axes[2].plot(ts, [p["path_error"] for p in history], color="#059669")
    axes[2].set(ylabel="Path error (m)", xlabel="Simulation time (s)")
    for ax in axes:
        ax.grid(alpha=.2)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    return fig


with st.sidebar:
    st.header("실험 조건")
    st.caption("값을 바꾼 뒤 아래 실행 버튼을 누르세요.")
    with st.form("simulation_settings"):
        slot_width = st.slider("주차칸 폭 (m)", 2.2, 3.8, 3.0, .1)
        start_x = st.slider("출발 x 좌표 (m)", 3.0, 8.0, 6.0, .2)
        start_y = st.slider("출발 y 좌표 (m)", 2.0, 6.5, 4.8, .1)
        max_steer = st.slider("최대 앞바퀴 조향각 (°)", 25, 40, 35)
        target_speed = st.slider("목표 속력 (m/s)", .3, 1.0, .6, .1)
        with st.expander("PID 속도 제어 계수"):
            kp = st.slider("Kp · 현재 속도 오차", .5, 3.5, 1.8, .1)
            ki = st.slider("Ki · 누적 속도 오차", .0, .5, .12, .01)
            kd = st.slider("Kd · 오차의 변화율", .0, .2, .04, .01)
        with st.expander("가상 센서 · SLAM", expanded=True):
            use_slam = st.checkbox("EKF-SLAM 관측 보정 사용", value=True)
            gyro_bias = st.slider("자이로 바이어스 (°/s)", -.5, .5, .2, .05)
            gyro_noise = st.slider("자이로 잡음 표준편차 (°/s)", .0, .8, .15, .05)
            seed = st.number_input("난수 seed · 재현용", min_value=0, max_value=9999, value=7, step=1)
            st.caption("보정을 끄면 자이로·휠 측정만으로 위치를 추정합니다.")
        obstacle_demo = st.checkbox("ADAS: 돌발 장애물 제동 실험", value=False)
        submitted = st.form_submit_button("경로 계산 · 주차 실행", type="primary", width="stretch")
    st.divider()
    st.caption("차량 길이 4.4 m · 폭 1.8 m\n\n축간거리 2.6 m · 후진 주차")
    st.caption("사전 지도에서 경로를 계획하고, 센서로 추정한 차량 위치로 제어합니다.")

config = Config(slot_width=slot_width, start_x=start_x, start_y=start_y,
                max_steer_deg=float(max_steer), target_speed=target_speed,
                kp=kp, ki=ki, kd=kd, use_slam=use_slam,
                gyro_bias_deg=gyro_bias, gyro_noise_deg=gyro_noise,
                seed=int(seed), obstacle_demo=obstacle_demo)

st.markdown('<div class="eyebrow">SELF-PARKING LAB</div>', unsafe_allow_html=True)
st.title("자율주차 실험실 · 센서와 SLAM")
st.markdown('<div class="intro">가상 센서로 위치와 지도를 추정하고, 추정한 위치로 주차를 제어합니다.</div>',
            unsafe_allow_html=True)

if submitted or "result" not in st.session_state:
    with st.spinner("가능한 경로를 찾고 차량의 움직임을 계산하고 있습니다…"):
        st.session_state.result = simulate(config)
    st.session_state.active_config = config
    st.session_state.frame = 0
    st.session_state.playing = False
    st.session_state.run_number = st.session_state.get("run_number", 0)+1

result = st.session_state.result
active_config = st.session_state.active_config
history = result.history

if result.success:
    st.success("주차 성공 · " + result.reason)
elif (result.metrics.get("aeb_triggered") and not result.metrics["collision"]
      and abs(history[-1]["v"]) <= .001):
    st.warning("ADAS 안전 정지 · " + result.reason)
elif not result.plan.success:
    st.warning("경로 탐색 실패 · " + result.reason)
else:
    st.error("주차 미완료 · " + result.reason)

st.caption("아래 지표는 계산이 끝난 전체 주행 결과입니다. 재생 화면은 원하는 시점으로 이동할 수 있습니다.")
m = result.metrics
columns = st.columns(4)
columns[0].metric("최종 위치 오차", f'{m["position_error"]:.3f} m')
columns[1].metric("최종 방향 오차", f'{m["heading_error_deg"]:.2f}°')
columns[2].metric("시뮬레이션 시간", f'{m["parking_time"]:.1f} s')
columns[3].metric("충돌", "발생" if m["collision"] else "없음")

replay_tab, sensor_tab, analysis_tab, experiment_tab, theory_tab = st.tabs(
    ["주차 시뮬레이션", "센서 · SLAM 지도", "주행 데이터", "비교 실험", "적용 기술 · 출처"])

with replay_tab:
    controls = st.columns([1, 1, 1, 1.4])
    if controls[0].button("▶ 재생", width="stretch", disabled=len(history)<2):
        if st.session_state.frame >= len(history)-1:
            st.session_state.frame = 0
        st.session_state.playing = True
        st.session_state.play_wall = time.monotonic()
        st.session_state.play_t = history[st.session_state.frame]["t"]
    if controls[1].button("Ⅱ 일시정지", width="stretch"):
        st.session_state.playing = False
    if controls[2].button("↺ 처음으로", width="stretch"):
        st.session_state.playing = False
        st.session_state.frame = 0
    playback_speed = controls[3].selectbox("재생 배속", [.5, 1.0, 2.0, 4.0], index=2)
    # 전체 화면이 다시 실행되면 현재 프레임을 기준으로 재생 시계를 재설정한다.
    # 그래픽 재생 속도와 실제 시뮬레이션 dt는 서로 다른 값이다.
    if st.session_state.playing:
        st.session_state.play_wall = time.monotonic()
        st.session_state.play_t = history[st.session_state.frame]["t"]

    def seek_frame():
        st.session_state.frame = st.session_state.seek_frame
        st.session_state.playing = False

    if len(history) > 1:
        st.session_state.seek_frame = st.session_state.frame
        st.slider("프레임 직접 선택", 0, len(history)-1, key="seek_frame",
                  disabled=st.session_state.playing, on_change=seek_frame)

    # Streamlit 부분 재실행: 모델을 다시 계산하지 않고 저장된 주행 기록만 재생.
    @st.fragment(run_every=.2 if st.session_state.playing else None)
    def replay():
        if st.session_state.playing:
            shown_time = st.session_state.play_t + (
                time.monotonic()-st.session_state.play_wall)*playback_speed
            times = [r["t"] for r in history]
            st.session_state.frame = min(len(history)-1,
                                        max(0, bisect.bisect_right(times, shown_time)-1))
        index = st.session_state.frame
        current = history[index]
        c1, c2, c3 = st.columns(3)
        c1.caption(f'재생 시각: {current["t"]:.2f} / {history[-1]["t"]:.2f} s')
        direction = "전진" if current["v"] > .02 else "후진" if current["v"] < -.02 else "정지"
        c2.caption(f'차량 상태: {direction} · {current["v"]:.2f} m/s')
        c3.caption(f'앞바퀴 조향각: {math.degrees(current["steer"]):.1f}°')
        st.caption(f'위치 추정 오차 {current["pose_error"]:.3f} m · '
                   f'랜드마크 관측 {current["observations"]}개 · ADAS {current["safety_state"]}')
        display_figure(draw_scene(result, index), alt="주차장, 목표 경로와 실제 차량의 위치")
        if st.session_state.playing and index == len(history)-1:
            st.session_state.playing = False
            st.rerun()

    replay()
    st.caption("주황 점선: 계획 경로 · 파란 선: 실제 경로 · 보라 점선/차체 윤곽: 추정 경로/자세 · 빨간 장애물: 돌발 물체")

with sensor_tab:
    st.subheader("가상 자이로와 위치 추정")
    st.caption("실제 상태는 물리 계산·센서 생성·평가에 사용하고, 제어기는 센서로 추정한 위치·방향을 사용합니다.")
    e1, e2, e3 = st.columns(3)
    e1.metric("최종 위치 추정 오차", f'{m["pose_estimation_error"]:.3f} m')
    e2.metric("최종 방향 추정 오차", f'{m["heading_estimation_error_deg"]:.2f}°')
    e3.metric("추정한 랜드마크", f'{m["map_landmark_count"]}개')
    display_figure(draw_estimation(history), alt="실제 방향·추정 방향·자이로 적분 방향, 위치 추정 오차와 거리 센서 기록")
    st.caption("거리 그래프는 주행 방향 5개 가상 광선의 최소 거리입니다. 최대 측정 범위는 4 m이며, 4 m 표시는 범위 안에서 감지한 물체가 없다는 뜻일 수 있습니다.")
    st.subheader("관측으로 만든 랜드마크 지도 · 최종 시점")
    if result.estimated_landmarks:
        display_figure(draw_learned_map(result), alt="가상 랜드마크의 실제 위치와 EKF-SLAM으로 추정한 지도")
        map_rows = [{"id": key, **value} for key, value in result.estimated_landmarks.items()]
        st.download_button("추정 랜드마크 지도 CSV", csv_bytes(map_rows),
                           file_name="slam_landmarks.csv", mime="text/csv")
    else:
        st.info("관측 보정을 사용하지 않았거나 관측 지도가 아직 없습니다.")
    st.caption("회색 십자표시는 평가용 실제 위치입니다. 추정기는 이 좌표를 전달받지 않습니다. 보라 오차막대는 각 좌표의 ±2표준편차입니다.")
    st.markdown("경로 계획에는 제공된 주차장 지도를 사용합니다. SLAM으로 학습하는 지도는 관측한 랜드마크의 점 지도이며, 벽·장애물 전체를 복원한 지도는 아닙니다.")

with analysis_tab:
    st.subheader("속도·조향·경로 오차")
    st.caption("속도가 음수이면 후진입니다. 모든 그래프는 동일한 시뮬레이션 기록을 사용합니다.")
    display_figure(draw_signals(history), alt="시간에 따른 목표 속도와 실제 속도, 조향각, 경로 오차")
    st.download_button("주행 기록 CSV 다운로드", csv_bytes(history),
                       file_name="parking_history.csv", mime="text/csv")
    st.download_button("현재 조건·결과 CSV 다운로드", csv_bytes([summary_row(result, active_config)]),
                       file_name="parking_result.csv", mime="text/csv")
    with st.expander("기록 열과 단위"):
        st.markdown("""
        - `t`: 시간(s), `x, y`: 뒤 차축 중심 좌표(m), `yaw`: 차체 방향(rad)
        - `v`: 실제 속도(m/s), `v_ref`: 목표 속도(m/s), `a`: 가속도(m/s²)
        - `steer`: 앞바퀴 조향각(rad), `path_error`: 경로 이탈 거리(m)
        - `heading_error`: 경로 기준 방향 오차(rad), `segment`: 현재 경로 구간
        - `x_est, y_est, yaw_est`: 센서 기반 추정 자세, `pose_error`: 평가용 실제 위치와의 차이(m)
        - `wheel_meas`: 가상 휠 속도계 측정(m/s), `gyro_meas`: 가상 자이로 측정(rad/s)
        - `gyro_yaw`: 자이로만 적분한 방향(rad), `heading_est_error`: 추정 방향 − 실제 방향(rad)
        - `observations`: 이번 시점의 랜드마크 관측 수, `range_min`: 이동 방향의 감지 거리(m)
        - `landmark_count`: 지금까지 추정 지도에 추가한 랜드마크 수
        - `safety_state, aeb_active`: ADAS 경고 상태와 비상 제동 개입 여부
        """)
    with st.expander("상세 기록 보기"):
        st.dataframe(history, hide_index=True, width="stretch")

with experiment_tab:
    st.subheader("SLAM 보정의 효과 비교")
    st.write("같은 초기 조건·센서 잡음 설정·seed로 SLAM 사용과 자이로·휠 추측항법을 비교합니다. 돌발 장애물 데모는 이 비교에서 끕니다.")
    if st.button("SLAM 켜기 / 끄기 비교"):
        comparison = []
        with st.spinner("두 가지 위치 추정 방법을 비교하고 있습니다…"):
            for enabled in [False, True]:
                case = replace(active_config, use_slam=enabled, obstacle_demo=False)
                comparison.append(summary_row(simulate(case), case))
        st.session_state.localization_comparison = comparison
    if "localization_comparison" in st.session_state:
        st.dataframe(st.session_state.localization_comparison, hide_index=True, width="stretch")
        st.download_button("위치 추정 비교 CSV", csv_bytes(st.session_state.localization_comparison),
                           file_name="slam_comparison.csv", mime="text/csv")
    st.divider()
    st.subheader("주차칸의 폭이 달라지면?")
    st.write("폭 2.2·2.6·3.0 m에 동일한 다섯 출발 위치를 적용합니다. 차량과 제어 계수는 현재 실행 조건으로 고정합니다.")
    poses = [(4.0, 4.2), (5.0, 4.5), (6.0, 4.8), (7.0, 5.1), (8.0, 5.4)]
    st.caption("출발 위치 (x, y), 단위 m: " + " / ".join(str(p) for p in poses))
    if st.button("15개 조건 비교 실행", type="primary"):
        rows = []
        progress = st.progress(0, text="조건별 주차를 계산하는 중입니다.")
        for width in [2.2, 2.6, 3.0]:
            for px, py in poses:
                case = replace(active_config, slot_width=width, start_x=px, start_y=py,
                               obstacle_demo=False)
                case_result = simulate(case)
                rows.append(summary_row(case_result, case))
                progress.progress(len(rows)/15, text=f"{len(rows)} / 15개 조건 완료")
        st.session_state.experiment_rows = rows
        st.session_state.experiment_config = asdict(active_config)
    if "experiment_rows" in st.session_state:
        rows = st.session_state.experiment_rows
        used = st.session_state.experiment_config
        st.caption(f'저장된 실험 조건: 최대 조향각 {used["max_steer_deg"]:.0f}°, '
                   f'목표 속력 {used["target_speed"]:.1f} m/s, '
                   f'PID = ({used["kp"]}, {used["ki"]}, {used["kd"]})')
        totals = []
        for width in [2.2, 2.6, 3.0]:
            group = [r for r in rows if r["주차칸 폭(m)"] == width]
            success_count = sum(r["주차 판정"] == "성공" for r in group)
            totals.append({"주차칸 폭(m)": width, "성공(회)": success_count,
                           "전체(회)": len(group), "성공률(%)": success_count/len(group)*100})
        st.dataframe(totals, hide_index=True, width="stretch")
        st.dataframe(rows, hide_index=True, width="stretch")
        st.download_button("15조건 결과 CSV 다운로드", csv_bytes(rows),
                           file_name="parking_experiment_15.csv", mime="text/csv")
        st.caption("정해진 seed와 15가지 상황에서의 성공률입니다. 돌발 장애물 데모는 끄며, 실제 도로의 일반적인 성공률을 뜻하지 않습니다.")

with theory_tab:
    st.subheader("책의 개념을 코드에 연결하기")
    st.write("이정원 지음, 보누스 『자동차 자율주행 기술 교과서』의 공개 목차와 저자 공개 글을 참고했습니다.")
    st.dataframe([
        {"책의 관련 절": "01-10", "주제": "자동주차", "이번 코드": "주차 목표·동작·완료 판정"},
        {"책의 관련 절": "01-06·01-07", "주제": "ADAS·긴급 제동", "이번 코드": "가상 거리 감지·경고·저속 비상 제동"},
        {"책의 관련 절": "02-03", "주제": "PID 제어", "이번 코드": "목표 속도와 휠 속도 측정값의 오차 보정"},
        {"책의 관련 절": "02-05", "주제": "피드백·모델 기반 제어", "이번 코드": "매 시간 단계마다 조향·속도 재계산"},
        {"책의 관련 절": "02-06", "주제": "상태 표현", "이번 코드": "위치·방향·속도로 차량 상태 저장"},
        {"책의 관련 절": "02-11", "주제": "조향 제어", "이번 코드": "조향 한계와 축간거리를 반영한 회전"},
        {"책의 관련 절": "04-05", "주제": "자이로 센서", "이번 코드": "각속도 측정에 잡음·바이어스를 추가하고 방향 예측"},
        {"책의 관련 절": "04-09", "주제": "SLAM", "이번 코드": "거리·방향 관측으로 차량 자세와 랜드마크 지도 공동 추정"},
        {"책의 관련 절": "04-11", "주제": "경로 탐색", "이번 코드": "직선·원호 후보 경로 비교"},
        {"책의 관련 절": "06-09", "주제": "가상환경 평가", "이번 코드": "오차·충돌·시간 기록 및 조건별 비교"},
    ], hide_index=True, width="stretch")
    st.markdown("""
    **구현을 위해 추가한 방법**  
    운동학적 자전거 모델, 직선·원호 경로, EKF-SLAM의 야코비안·공분산 계산,
    차체 다각형 충돌 검사와 저속 제동 판단식은 이번 프로젝트의 구현 방법입니다.
    책에 동일한 수식이나 코드가 있다고 주장하지 않습니다.
    04-11의 다익스트라 알고리즘 자체를 구현한 것은 아닙니다.

    **모델의 범위**  
    출발 자세와 계획용 주차장 지도는 제공됩니다. 이후 위치 추정에는 가상 센서만 사용하고,
    랜드마크 좌표는 관측으로 학습합니다. 랜드마크 ID 식별은 정확하다고 가정합니다.
    실제 센서 연결·카메라 영상 처리·딥러닝·PWM 출력·타이어 미끄러짐은 포함하지 않습니다.
    ADAS는 주차와 제한된 거리 광선 기반 저속 경고·제동을 구현합니다.
    제한된 경로 후보를 탐색하므로 경로를 찾지 못해도 모든 가능한 주차 동작이 불가능하다는 뜻은 아닙니다.

    **참고자료**
    - [책 정보와 목차](https://bnk.kpipa.or.kr/home/v3/addition/adiPromoMetaDataView02/seq_20240625134701632688)
    - [이정원: 자동주차](https://brunch.co.kr/@nostalgia9/443)
    - [이정원: PID 제어](https://brunch.co.kr/@nostalgia9/450)
    - [이정원: 모델링과 피드백](https://brunch.co.kr/@nostalgia9/455)
    - [차량 운동학 방정식](https://www.mathworks.com/help/robotics/ug/mobile-robot-kinematics-equations.html)
    - [차체 형상을 고려한 충돌 검사](https://www.mathworks.com/help/nav/ug/enable-vehicle-collision-checking-for-path-planning-using-hybrid-a-star.html)
    - [EKF 기반 랜드마크 SLAM](https://www.mathworks.com/help/nav/ug/ekf-based-landmark-slam.html)
    - [자이로가 측정하는 물리량](https://www.analog.com/en/resources/faqs/faq_what_is_an_accelerometer_and_a_gyroscope.html)
    - [저속 주차 긴급 제동 개념](https://www.bosch-mobility.com/en/solutions/assistance-systems/maneuver-emergency-braking/)
    """)

st.divider()
st.caption("자율주차 실험실 v2 · 가상 센서 / EKF-SLAM / 저속 ADAS · 코드의 한국어 주석에서 출처와 구현 방법을 확인하세요.")
