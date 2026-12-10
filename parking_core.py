"""자동주차 교육용 시뮬레이션: 화면과 분리된 순수 Python 계산 코드.

도서: 이정원, 『자동차 자율주행 기술 교과서』, 보누스(2024).
공개 목차로 확인한 관련 절: 01-10(자동주차), 02-03(PID),
02-05(피드백), 02-06(상태), 02-10(제동), 02-11(조향),
04-11(경로 탐색), 06-09(가상환경 평가).
책의 전체 본문을 전재하거나 책에 코드가 있다고 주장하지 않는다.
자전거 모델, 직선·원호 후보 탐색, 아래 조향식, SAT 충돌 검사는 구현 확장이다.
이 코드는 다익스트라/Hybrid A*/딥러닝/실제 센서/PWM을 구현하지 않는다.

참고:
https://bnk.kpipa.or.kr/home/v3/addition/adiPromoMetaDataView02/seq_20240625134701632688
https://brunch.co.kr/@nostalgia9/443  (저자의 자동주차 공개 글)
https://brunch.co.kr/@nostalgia9/450  (저자의 PID 공개 글)
https://brunch.co.kr/@nostalgia9/455  (저자의 피드백 공개 글)
https://www.mathworks.com/help/robotics/ug/mobile-robot-kinematics-equations.html

모든 길이는 m, 시간은 s, 내부 각도는 rad이다. (x,y)는 뒤 차축 중심이다.
지도와 자기 위치를 정확히 안다고 가정하며 저속에서 옆 미끄럼을 무시한다.
"""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class Vehicle:
    length: float = 4.4
    width: float = 1.8
    wheelbase: float = 2.6
    rear_overhang: float = 0.9


@dataclass(frozen=True)
class Config:
    slot_width: float = 3.0
    start_x: float = 6.0
    start_y: float = 4.8
    max_steer_deg: float = 35.0
    target_speed: float = 0.6
    kp: float = 1.8
    ki: float = 0.12
    kd: float = 0.04
    dt: float = 0.05
    max_time: float = 90.0


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Obstacle:
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass
class World:
    vehicle: Vehicle
    slot: tuple
    bounds: tuple
    obstacles: list
    start: Pose
    goal: Pose


@dataclass(frozen=True)
class PathPoint:
    x: float
    y: float
    yaw: float
    direction: int
    steer: float
    s: float


@dataclass
class Segment:
    points: list
    direction: int
    label: str

    @property
    def length(self):
        return self.points[-1].s if self.points else 0.0


@dataclass
class PlanResult:
    success: bool
    reason: str
    path: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


@dataclass
class SimResult:
    success: bool
    reason: str
    history: list
    metrics: dict
    plan: PlanResult
    world: World


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clip(x, low, high):
    return max(low, min(high, x))


def build_world(config):
    half = config.slot_width / 2
    # 목표 자세는 뒤 차축 중심 (0,-4.2), 차의 앞쪽이 위(+y)를 향한다.
    # 같은 y 위치에 세워진 두 차량 사이로 후진 주차한다.
    obstacles = [
        Obstacle("left parked car", -half - 2.05, -5.1, -half - .25, -.7),
        Obstacle("right parked car", half + .25, -5.1, half + 2.05, -.7),
    ]
    return World(Vehicle(), (-half, -5.6, half, 0.0), (-9., -6., 12., 10.5),
                 obstacles, Pose(config.start_x, config.start_y, 0.),
                 Pose(0., -4.2, math.pi / 2))


def vehicle_corners(x, y, yaw, vehicle=None):
    """차체 중심이 아닌 뒤 차축 중심을 기준으로 회전 사각형을 계산한다."""
    vehicle = vehicle or Vehicle()
    front = vehicle.length - vehicle.rear_overhang
    rear, half = -vehicle.rear_overhang, vehicle.width / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + a*c - b*s, y + a*s + b*c)
            for a, b in [(front, half), (front, -half), (rear, -half), (rear, half)]]


def polygons_overlap(a, b):
    """구현 확장: 분리축 정리(SAT). 모서리까지 포함한 차체 충돌 검사."""
    for poly in (a, b):
        for i, p in enumerate(poly):
            q = poly[(i + 1) % len(poly)]
            axis = (-(q[1]-p[1]), q[0]-p[0])
            pa = [r[0]*axis[0] + r[1]*axis[1] for r in a]
            pb = [r[0]*axis[0] + r[1]*axis[1] for r in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def collision_at(x, y, yaw, world, margin=.03):
    corners = vehicle_corners(x, y, yaw, world.vehicle)
    xmin, ymin, xmax, ymax = world.bounds
    if any(not (xmin+margin <= px <= xmax-margin and ymin+margin <= py <= ymax-margin)
           for px, py in corners):
        return "주차장 경계"
    for obs in world.obstacles:
        rect = [(obs.xmin-margin, obs.ymin-margin), (obs.xmax+margin, obs.ymin-margin),
                (obs.xmax+margin, obs.ymax+margin), (obs.xmin-margin, obs.ymax+margin)]
        if polygons_overlap(corners, rect):
            return obs.name
    return None


def _line(points, end_x, end_y, yaw, direction):
    prev = points[-1]
    length = math.hypot(end_x-prev.x, end_y-prev.y)
    n = max(1, math.ceil(length/.04))
    for i in range(1, n+1):
        f = i/n
        points.append(PathPoint(prev.x+(end_x-prev.x)*f, prev.y+(end_y-prev.y)*f,
                                yaw, direction, 0., prev.s+length*f))


def _candidate(config, world, radius):
    """구현 확장: 직선 + 90도 원호 + 직선. 범용 최단경로 탐색은 아니다.

    후진의 경우 v<0, 오른쪽 조향 delta<0이면 yaw는 증가한다.
    후륜 중심 원호: x=R(1-sin(theta)), y=Y-R(1-cos(theta)).
    필요하면 먼저 앞으로 이동하고 완전히 정지한 후 후진한다.
    """
    start, segments = world.start, []
    alignment_x = start.x
    if start.x < radius + .2:
        alignment_x = radius + .6
        pts = [PathPoint(start.x, start.y, 0., 1, 0., 0.)]
        _line(pts, alignment_x, start.y, 0., 1)
        segments.append(Segment(pts, 1, "전진 준비"))
    pts = [PathPoint(alignment_x, start.y, 0., -1, 0., 0.)]
    _line(pts, radius, start.y, 0., -1)
    s0 = pts[-1].s
    steer = -math.atan(world.vehicle.wheelbase/radius)
    n = math.ceil((math.pi/2)*radius/.04)
    for i in range(1, n+1):
        theta = (math.pi/2)*i/n
        pts.append(PathPoint(radius*(1-math.sin(theta)),
                             start.y-radius*(1-math.cos(theta)),
                             theta, -1, steer, s0+radius*theta))
    if pts[-1].y < world.goal.y:
        return []
    _line(pts, world.goal.x, world.goal.y, world.goal.yaw, -1)
    segments.append(Segment(pts, -1, "후진 주차"))
    return segments


def plan_parking(config, world=None):
    """[책 연결 01-10/04-11] 이동 경로를 결정하되 구현은 원호 후보 탐색.

    모든 후보에 차체 충돌 검사를 수행한다. 탐색 실패는 이 제한된
    경로 계열에서의 실패이며, 다른 주차 전략도 불가능하다는 뜻은 아니다.
    """
    world = world or build_world(config)
    if not (0 < config.dt <= .1 and 0 < config.target_speed <= 2
            and 10 <= config.max_steer_deg <= 50 and config.max_time > 0):
        return PlanResult(False, "시간 간격·속도·조향각 설정을 확인하세요.")
    if config.slot_width < world.vehicle.width + .10:
        return PlanResult(False, "주차칸이 차량 폭과 여유 공간보다 좁습니다.")
    hit = collision_at(world.start.x, world.start.y, world.start.yaw, world)
    if hit:
        return PlanResult(False, "출발 위치에서 충돌합니다: " + hit)
    radius_min = world.vehicle.wheelbase/math.tan(math.radians(config.max_steer_deg))
    tested = 0
    for j in range(18):
        radius = radius_min + .12*j
        segments = _candidate(config, world, radius)
        tested += 1
        if segments and all(not collision_at(p.x, p.y, p.yaw, world)
                            for seg in segments for p in seg.points):
            path = [p for seg in segments for p in seg.points]
            return PlanResult(True, "충돌 없는 직선·원호 경로를 찾았습니다.", path, segments,
                              {"radius": radius, "min_radius": radius_min,
                               "candidate_count": tested,
                               "planned_length": sum(seg.length for seg in segments)})
    return PlanResult(False, "직선·원호 후보에서 충돌 없는 경로를 찾지 못했습니다. "
                      "출발 y 또는 최대 조향각을 높여 보세요.",
                      stats={"min_radius": radius_min, "candidate_count": tested})


class SpeedPID:
    """[책 연결 02-03/02-05] 목표 속도와 현재 속도의 오차 피드백.

    P: 현재 오차, I: 누적 오차, D: 측정 속도의 변화율.
    미분을 측정값에 적용해 목표 급변에 따른 derivative kick을 피한다.
    출력은 가속도이고, 적분 제한/출력 포화로 과도한 누적을 막는다.
    """
    def __init__(self, config):
        self.config, self.integral, self.previous_speed = config, 0., 0.

    def step(self, reference, speed, dt):
        c = self.config
        error = reference-speed
        trial = clip(self.integral+error*dt, -.8, .8)
        derivative = (speed-self.previous_speed)/dt
        raw = c.kp*error + c.ki*trial - c.kd*derivative
        output = clip(raw, -.9, .7)
        if abs(raw-output) < 1e-12 or error*(raw-output) < 0:
            self.integral = trial
        self.previous_speed = speed
        return output


def _closest_reference(segment, x, y, last_index):
    pts = segment.points
    lo, hi = max(0, last_index-3), min(len(pts)-1, last_index+90)
    best = None
    for i in range(lo, hi):
        a, b = pts[i], pts[i+1]
        dx, dy = b.x-a.x, b.y-a.y
        f = clip(((x-a.x)*dx+(y-a.y)*dy)/max(dx*dx+dy*dy, 1e-12), 0., 1.)
        rx, ry = a.x+f*dx, a.y+f*dy
        d2 = (x-rx)**2+(y-ry)**2
        if best is None or d2 < best[0]:
            yaw = a.yaw+f*wrap_angle(b.yaw-a.yaw)
            # b.steer is the control for the little interval a -> b.
            ref = PathPoint(rx, ry, yaw, segment.direction, b.steer, a.s+f*(b.s-a.s))
            best = d2, i, ref
    return best[1], best[2], math.sqrt(best[0])


def _advance(x, y, yaw, v, steer, dt, wheelbase):
    """[책 연결 02-06/02-11, 구현 확장] 저속 운동학적 자전거 모델.

    dx/dt=v*cos(yaw), dy/dt=v*sin(yaw), dyaw/dt=v/L*tan(delta).
    일정 입력 구간을 원호로 적분하여 Euler 누적 오차를 줄인다.
    """
    omega = v*math.tan(steer)/wheelbase
    if abs(omega) < 1e-10:
        return x+v*math.cos(yaw)*dt, y+v*math.sin(yaw)*dt, yaw
    new_yaw = yaw+omega*dt
    return (x+v/omega*(math.sin(new_yaw)-math.sin(yaw)),
            y-v/omega*(math.cos(new_yaw)-math.cos(yaw)), new_yaw)


def simulate(config, plan=None, world=None):
    """[책 연결 01-10/02-05/06-09] 계획 -> 실제 제어 -> 평가.

    경로를 따라 좌표를 복사하지 않고 가속도와 조향 입력으로 차량을 적분한다.
    원호 입력의 feedforward에 가로 오차·방향 오차 피드백을 더한다.
    위치/속도는 이상적으로 측정하며 센서 인식/SLAM은 구현하지 않는다.
    """
    world = world or build_world(config)
    plan = plan or plan_parking(config, world)
    x, y, yaw, speed, t, travelled = world.start.x, world.start.y, world.start.yaw, 0., 0., 0.
    history = [{"t": 0., "x": x, "y": y, "yaw": yaw, "v": 0., "steer": 0.,
                "v_ref": 0., "a": 0., "path_error": 0., "heading_error": 0., "segment": 0}]
    # 계획을 시작하기 전 이미 겹쳐 있는 경우도 충돌 상태로 기록한다.
    collision = bool(collision_at(x, y, yaw, world))
    success, reason, gear_changes = False, plan.reason, 0
    if plan.success:
        reason = "제어 시간 제한에 도달했습니다."
        for segment_index, segment in enumerate(plan.segments):
            # [02-10 제동] 변속은 실제 속도가 0이 된 이후에만 수행한다.
            if speed > 1e-9:
                reason = "정지하지 않은 상태에서 변속할 수 없습니다."
                break
            gear_changes += int(segment_index > 0)
            pid, nearest, stopping = SpeedPID(config), 0, False
            while t < config.max_time:
                nearest, ref, distance = _closest_reference(segment, x, y, nearest)
                remaining = max(0., segment.length-ref.s)
                lateral = -(x-ref.x)*math.sin(ref.yaw)+(y-ref.y)*math.cos(ref.yaw)
                heading = wrap_angle(yaw-ref.yaw)
                # 후진에서도 안정적인 부호: 방향 오차 항에 gear를 곱한다.
                curvature = math.tan(ref.steer)/world.vehicle.wheelbase
                steering = math.atan(world.vehicle.wheelbase*(curvature
                                      - 1.1*segment.direction*heading - .7*lateral))
                limit = math.radians(config.max_steer_deg)
                steering = clip(steering, -limit, limit)
                # 목표 근처에서 속도를 낮추고 작은 잔여 거리에서는 제동한다.
                stopping = stopping or remaining < .045
                target = 0. if stopping else min(config.target_speed, .85*remaining)
                acceleration = pid.step(target, speed, config.dt)
                if stopping:
                    pid.integral = 0.
                    acceleration = -min(.9, speed/config.dt)
                new_speed = max(0., speed+acceleration*config.dt)
                signed_speed = segment.direction*(speed+new_speed)/2
                # 얇은 장애물 통과를 줄이기 위해 이동 구간 안에서도 2 cm 간격 검사.
                substeps = max(1, math.ceil(abs(signed_speed)*config.dt/.02))
                sub_dt = config.dt/substeps
                hit = None
                for _ in range(substeps):
                    nx, ny, nyaw = _advance(x, y, yaw, signed_speed, steering, sub_dt, world.vehicle.wheelbase)
                    travelled += math.hypot(nx-x, ny-y)
                    x, y, yaw = nx, ny, nyaw
                    t += sub_dt
                    hit = collision_at(x, y, yaw, world)
                    if hit:
                        break
                speed = new_speed
                # 로그의 시각/위치와 오차가 같은 스텝의 상태를 가리키도록 재측정.
                nearest, measured_ref, measured_error = _closest_reference(segment, x, y, nearest)
                measured_heading = wrap_angle(yaw-measured_ref.yaw)
                history.append({"t": t, "x": x, "y": y, "yaw": yaw,
                                "v": segment.direction*speed, "steer": steering,
                                "v_ref": segment.direction*target,
                                "a": segment.direction*acceleration, "path_error": measured_error,
                                "heading_error": measured_heading, "segment": segment_index})
                if hit:
                    collision, reason = True, "주행 중 충돌: " + hit
                    break
                if stopping and speed == 0.:
                    break
            if collision or t >= config.max_time:
                break
        # 성공은 경로 끝에 가깝다는 것뿐 아니라 차체 전체·자세·정지를 함께 검사.
        position_error = math.hypot(x-world.goal.x, y-world.goal.y)
        angle_error = abs(wrap_angle(yaw-world.goal.yaw))
        xmin, ymin, xmax, ymax = world.slot
        inside = all(xmin <= px <= xmax and ymin <= py <= ymax
                     for px, py in vehicle_corners(x, y, yaw, world.vehicle))
        success = (not collision and inside and position_error <= .15
                   and angle_error <= math.radians(5.) and speed <= .001)
        if success:
            reason = "주차 완료: 위치·방향·차체 포함·정지 조건을 만족했습니다."
        elif not collision and t < config.max_time:
            reason = "주행은 끝났지만 주차 완료 기준을 만족하지 못했습니다."
    metrics = {"position_error": math.hypot(x-world.goal.x, y-world.goal.y),
               "heading_error_deg": abs(math.degrees(wrap_angle(yaw-world.goal.yaw))),
               "parking_time": t, "collision": collision, "path_length": travelled,
               "max_path_error": max(row["path_error"] for row in history),
               "gear_changes": gear_changes}
    return SimResult(success, reason, history, metrics, plan, world)
