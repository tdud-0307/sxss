"""자동주차 + 가상 센서 + 랜드마크 EKF-SLAM 교육용 모델(v2).

도서: 이정원, 『자동차 자율주행 기술 교과서』, 보누스(2024).
관련 절: 01-10 자동주차, 02-03 PID, 02-05 피드백, 02-11 조향,
04-05 자이로, 04-09 SLAM, 06-09 가상환경 평가.
공개 목차·저자 글의 개념을 연결했다. 책 전체 본문이나 특정 쪽을 인용한
코드가 아니며, 자전거 모델·기하학적 계획·랜드마크 EKF·SAT는 구현 확장이다.

구분이 중요하다:
* 진실 상태/랜드마크: 차량 물리·가상 센서 생성·충돌/오차 평가·그림만 사용.
* SLAM: 알려진 초기 자세를 좌표 앵커로 하고, 위치를 모르는 표지들의
  ID/거리/방위각 관측과 휠 속도/자이로 각속도만 입력받는다.
* 경로 계획: 사전에 제공한 주차장 배치도와 목표를 사용한다.
  학습한 랜드마크 지도는 별도 지도이다. 전체 주차장 지도를 처음부터
  탐색하는 기능까지 구현한 것은 아니다.
* 제어: 진실 위치 대신 SLAM/추측항법으로 추정한 위치를 사용한다.

센서는 모두 가상이다. SLAM의 표지 ID는 이미 식별된다고 가정하므로
영상 특징 추출·복잡한 데이터 연관은 생략한다. 루프 폐쇄는 별도 기능으로
구현하지 않지만, 재관측한 표지의 오차가 위치와 지도를 함께 수정한다.
ADAS 중 자동주차·거리 경고·저속 AEB를 단순화했다. 전체 ADAS가 아니다.

참고:
https://bnk.kpipa.or.kr/home/v3/addition/adiPromoMetaDataView02/seq_20240625134701632688
https://brunch.co.kr/@nostalgia9/443
https://brunch.co.kr/@nostalgia9/450
https://brunch.co.kr/@nostalgia9/455
https://www.mathworks.com/help/robotics/ug/mobile-robot-kinematics-equations.html
https://www.mathworks.com/help/nav/ug/ekf-based-landmark-slam.html

길이 m, 시간 s, 내부 각도 rad. (x,y)는 뒤 차축 중심이고 저속 옆 미끄럼을 무시한다.
"""

from dataclasses import dataclass, field
import math

import numpy as np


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
    seed: int = 7
    gyro_bias_deg: float = 0.2       # 가상 자이로의 일정한 오차(deg/s)
    gyro_noise_deg: float = 0.15     # 각속도 측정 잡음의 표준편차(deg/s)
    wheel_noise_std: float = 0.015   # 휠 속도계 잡음 표준편차(m/s)
    range_noise_std: float = 0.02    # 랜드마크 거리 잡음 표준편차(m)
    bearing_noise_deg: float = 0.3   # 랜드마크 방위각 잡음 표준편차(deg)
    use_slam: bool = True
    obstacle_demo: bool = False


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


@dataclass(frozen=True)
class Landmark:
    id: int
    x: float
    y: float


@dataclass
class World:
    vehicle: Vehicle
    slot: tuple
    bounds: tuple
    obstacles: list
    start: Pose
    goal: Pose
    landmarks: list = field(default_factory=list)
    demo_spawn_time: float = 3.0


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
    estimated_landmarks: dict = field(default_factory=dict)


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
                 Pose(0., -4.2, math.pi / 2),
                 [Landmark(i, px, py) for i, (px, py) in enumerate([
                     (-6., 2.), (-4., 7.8), (2., 9.), (9., 7.), (10., 1.),
                     (-4.8, -5.5), (4.8, -5.5), (0., -5.8)])])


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


class LandmarkEKFSLAM:
    """[책 연결 04-09 / 구현 확장] 위치와 표지 지도를 함께 추정하는 EKF.

    상태: [차량 x, y, yaw, 표지1 x, y, 표지2 x, y, ...].
    초기 자세만 주어진 좌표 앵커이고, 표지의 세계 좌표는 받지 않는다.
    predict에는 휠 속도·자이로 측정, observe에는 ID·거리·방위각만 입력.
    새 표지는 관측으로 초기화하고 차량-표지 간 교차 공분산도 생성한다.
    재관측 때에는 공동 상태와 공분산을 수정하므로 지도만 그리는 방식이 아니다.
    """

    def __init__(self, initial_pose, config):
        self.mean = np.array([initial_pose.x, initial_pose.y, initial_pose.yaw], dtype=float)
        self.cov = np.diag([.005**2, .005**2, math.radians(.1)**2])
        self.indices = {}
        self.range_std = max(config.range_noise_std, .001)
        self.bearing_std = math.radians(max(config.bearing_noise_deg, .01))
        self.speed_std = max(config.wheel_noise_std, .003)
        # 일정한 자이로 편향을 상태로 추정하지는 않으며, 각속도 불확실성을 포함한다.
        self.rate_std = math.radians(max(config.gyro_noise_deg, .05)+.3)
        self.measurement_cov = np.diag([self.range_std**2, self.bearing_std**2])
        self.update_count = 0

    @property
    def pose(self):
        return Pose(*map(float, self.mean[:3]))

    def predict(self, wheel_speed, gyro_rate, dt):
        """[04-05 자이로] 측정 각속도를 적분하고 휠 속도로 이동을 예측한다."""
        theta = self.mean[2]
        middle = theta + gyro_rate*dt/2
        c, s = math.cos(middle), math.sin(middle)
        self.mean[0] += wheel_speed*c*dt
        self.mean[1] += wheel_speed*s*dt
        self.mean[2] = wrap_angle(theta + gyro_rate*dt)
        n = len(self.mean)
        g = np.eye(n)
        g[0, 2], g[1, 2] = -wheel_speed*s*dt, wheel_speed*c*dt
        control_jacobian = np.array([
            [c*dt, -.5*wheel_speed*s*dt*dt],
            [s*dt, .5*wheel_speed*c*dt*dt],
            [0., dt]])
        q = np.diag([self.speed_std**2, self.rate_std**2])
        self.cov = g @ self.cov @ g.T
        self.cov[:3, :3] += control_jacobian @ q @ control_jacobian.T
        self.cov = (self.cov+self.cov.T)/2

    def observe(self, landmark_id, distance, bearing):
        """진실 좌표를 받지 않는 거리-방위 관측 인터페이스. ID는 알려진다고 가정."""
        if distance <= .05 or not np.isfinite([distance, bearing]).all():
            return
        if landmark_id not in self.indices:
            self._add_landmark(landmark_id, distance, bearing)
            return  # 같은 관측을 초기화와 보정에 두 번 사용하지 않는다.
        index = self.indices[landmark_id]
        dx = self.mean[index]-self.mean[0]
        dy = self.mean[index+1]-self.mean[1]
        squared = max(dx*dx+dy*dy, 1e-10)
        predicted_range = math.sqrt(squared)
        predicted_bearing = wrap_angle(math.atan2(dy, dx)-self.mean[2])
        innovation = np.array([distance-predicted_range,
                               wrap_angle(bearing-predicted_bearing)])
        h = np.zeros((2, len(self.mean)))
        h[:, :3] = [[-dx/predicted_range, -dy/predicted_range, 0.],
                     [dy/squared, -dx/squared, -1.]]
        h[:, index:index+2] = [[dx/predicted_range, dy/predicted_range],
                               [-dy/squared, dx/squared]]
        innovation_cov = h @ self.cov @ h.T + self.measurement_cov
        gain = np.linalg.solve(innovation_cov, h @ self.cov).T
        self.mean += gain @ innovation
        self.mean[2] = wrap_angle(self.mean[2])
        # Joseph 형태로 수치 오차에 의한 공분산 비대칭/음수 문제를 줄인다.
        identity_minus_kh = np.eye(len(self.mean))-gain @ h
        self.cov = (identity_minus_kh @ self.cov @ identity_minus_kh.T
                    + gain @ self.measurement_cov @ gain.T)
        self.cov = (self.cov+self.cov.T)/2
        self.update_count += 1

    def _add_landmark(self, landmark_id, distance, bearing):
        theta = self.mean[2]+bearing
        c, s = math.cos(theta), math.sin(theta)
        point = [self.mean[0]+distance*c, self.mean[1]+distance*s]
        j_pose = np.array([[1., 0., -distance*s], [0., 1., distance*c]])
        j_obs = np.array([[c, -distance*s], [s, distance*c]])
        cross = j_pose @ self.cov[:3, :]
        landmark_cov = (j_pose @ self.cov[:3, :3] @ j_pose.T
                        + j_obs @ self.measurement_cov @ j_obs.T)
        n = len(self.mean)
        augmented = np.empty((n+2, n+2))
        augmented[:n, :n] = self.cov
        augmented[n:, :n], augmented[:n, n:] = cross, cross.T
        augmented[n:, n:] = landmark_cov
        self.indices[landmark_id] = n
        self.mean = np.concatenate([self.mean, point])
        self.cov = augmented

    def map_estimate(self):
        return {key: {"x": float(self.mean[index]), "y": float(self.mean[index+1]),
                      "std_x": math.sqrt(max(0., self.cov[index, index])),
                      "std_y": math.sqrt(max(0., self.cov[index+1, index+1]))}
                for key, index in self.indices.items()}


# 외부에서 알고리즘의 이름을 쉽게 찾을 수 있게 제공하는 별칭.
EKFSLAM = LandmarkEKFSLAM


def _ray_rectangle(origin_x, origin_y, dx, dy, rectangle, maximum):
    """광선과 축 정렬 사각형의 최초 교차 거리. 센서 환경 계산 전용."""
    lo, hi = 0., maximum
    for origin, direction, a, b in [
        (origin_x, dx, rectangle[0], rectangle[2]),
        (origin_y, dy, rectangle[1], rectangle[3])]:
        if abs(direction) < 1e-10:
            if not a <= origin <= b:
                return maximum
        else:
            t1, t2 = (a-origin)/direction, (b-origin)/direction
            lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
            if hi < lo:
                return maximum
    return lo if 0 <= lo <= maximum else maximum


class VirtualSensors:
    """[책 연결 03-01/04-05] 진실 상태로 가상 측정값을 생성하는 센서 모형.

    진실 정보는 이 클래스 안에서만 측정값 생성에 사용하고 추정기로 보내지 않는다.
    휠 속도계와 자이로는 잡음, 자이로는 일정한 바이어스도 가진다.
    표지 센서는 360도 범위에서 ID·거리·방위각을 반환하며 가림도 검사한다.
    """

    def __init__(self, config):
        self.config = config
        # 센서별 독립 난수열. SLAM on/off를 바꾸어도 같은 잡음 표본을 사용한다.
        self.motion_rng = np.random.default_rng(config.seed)
        self.map_rng = np.random.default_rng(config.seed+101)

    def motion(self, signed_speed, angular_rate):
        c = self.config
        wheel = signed_speed+self.motion_rng.normal(0., c.wheel_noise_std)
        gyro = (angular_rate+math.radians(c.gyro_bias_deg)
                +self.motion_rng.normal(0., math.radians(c.gyro_noise_deg)))
        return float(wheel), float(gyro)

    def landmarks(self, x, y, yaw, world):
        measurements = []
        for point in world.landmarks:
            dx, dy = point.x-x, point.y-y
            distance = math.hypot(dx, dy)
            if not .1 < distance <= 12.:
                continue
            blocked = any(_ray_rectangle(
                x, y, dx/distance, dy/distance,
                (o.xmin, o.ymin, o.xmax, o.ymax), distance) < distance-.03
                for o in world.obstacles)
            if blocked:
                continue
            measured_range = distance+self.map_rng.normal(0., self.config.range_noise_std)
            measured_bearing = wrap_angle(math.atan2(dy, dx)-yaw+self.map_rng.normal(
                0., math.radians(self.config.bearing_noise_deg)))
            measurements.append((point.id, float(max(.05, measured_range)),
                                 float(measured_bearing)))
        return measurements

    def clearance(self, x, y, yaw, direction, world):
        """주행 방향의 범퍼 위 5곳에서 거리 측정. 현재 모델은 이상적인 거리 측정.

        양쪽 가장자리까지 검사하지만 광선은 유한하므로 완전한 안전 증명은 아니다.
        자동차를 향한 측면 장애물 전부를 검출하는 범용 AEB로 해석하지 않는다.
        """
        v = world.vehicle
        leading = v.length-v.rear_overhang if direction > 0 else -v.rear_overhang
        forward_x, forward_y = direction*math.cos(yaw), direction*math.sin(yaw)
        ranges = []
        for lateral in np.linspace(-v.width/2, v.width/2, 5):
            ox = x+leading*math.cos(yaw)-lateral*math.sin(yaw)
            oy = y+leading*math.sin(yaw)+lateral*math.cos(yaw)
            best = 4.0
            for obstacle in world.obstacles:
                best = min(best, _ray_rectangle(ox, oy, forward_x, forward_y,
                           (obstacle.xmin, obstacle.ymin, obstacle.xmax, obstacle.ymax), 4.0))
            # 외곽 경계까지의 거리도 가상 센서가 측정한다.
            xmin, ymin, xmax, ymax = world.bounds
            for origin, component, lower, upper in [(ox, forward_x, xmin, xmax),
                                                     (oy, forward_y, ymin, ymax)]:
                if abs(component) > 1e-9:
                    hit = ((upper if component > 0 else lower)-origin)/component
                    if hit >= 0:
                        best = min(best, hit)
            ranges.append(best)
        return float(min(ranges))


def _demo_obstacle(plan):
    """계획이 끝난 뒤에만 생성하는 미등록 장애물. 계획기는 좌표를 알지 못한다."""
    reverse = plan.segments[-1]
    point = min(reverse.points, key=lambda p: abs(p.s-min(4.3, reverse.length*.55)))
    return Obstacle("unexpected obstacle", point.x-.30, point.y-.30,
                    point.x+.30, point.y+.30)


def simulate(config, plan=None, world=None):
    """가상 센서 -> EKF-SLAM/추측항법 -> 경로 피드백 -> 실제 차량 -> 평가.

    진실 차량 상태는 이동/센서/충돌/성능 평가에만 쓰며, 조향에는 estimate를 쓴다.
    주차 경로의 지도와 목표는 사전에 알고 있는 주차장 배치도다.
    SLAM의 랜드마크 지도에는 미리 정답 좌표를 전달하지 않는다.
    """
    world = world or build_world(config)
    # 동일한 World를 반복 입력해도 동적 장애물이 사전 계획으로 유입되지 않게 복사.
    world = World(world.vehicle, world.slot, world.bounds,
                  [o for o in world.obstacles if o.name != "unexpected obstacle"],
                  world.start, world.goal, list(world.landmarks), world.demo_spawn_time)
    plan = plan or plan_parking(config, world)
    sensors = VirtualSensors(config)
    estimator = LandmarkEKFSLAM(world.start, config)
    x, y, yaw = world.start.x, world.start.y, world.start.yaw
    speed, t, travelled, gyro_yaw = 0., 0., 0., world.start.yaw
    wheel_meas, gyro_meas = sensors.motion(0., 0.)
    observations = sensors.landmarks(x, y, yaw, world)
    if config.use_slam:
        for observation in observations:
            estimator.observe(*observation)
    initial_clearance = sensors.clearance(x, y, yaw, -1, world)

    def record(direction, steer, target, acceleration, path_error, heading_error,
               segment_index, clearance, safety_state):
        estimate = estimator.pose
        return {"t": t, "x": x, "y": y, "yaw": yaw, "v": direction*speed,
                "steer": steer, "v_ref": direction*target, "a": direction*acceleration,
                "path_error": path_error, "heading_error": heading_error,
                "segment": segment_index, "x_est": estimate.x, "y_est": estimate.y,
                "yaw_est": estimate.yaw, "gyro_yaw": gyro_yaw, "gyro_meas": gyro_meas,
                "wheel_meas": wheel_meas,
                "pose_error": math.hypot(x-estimate.x, y-estimate.y),
                "heading_est_error": wrap_angle(estimate.yaw-yaw),
                "observations": len(observations), "landmark_count": len(estimator.indices),
                "range_min": clearance, "safety_state": safety_state,
                "aeb_active": safety_state in ("비상 제동", "AEB 정지")}

    history = [record(-1, 0., 0., 0., 0., 0., 0, initial_clearance, "정상")]
    collision = bool(collision_at(x, y, yaw, world))
    success, reason, gear_changes, aeb_latched = False, plan.reason, 0, False
    dynamic_added = False
    if plan.success:
        reason = "제어 시간 제한에 도달했습니다."
        for segment_index, segment in enumerate(plan.segments):
            if speed > 1e-9:
                reason = "정지하지 않은 상태에서 변속할 수 없습니다."
                break
            gear_changes += int(segment_index > 0)
            pid, nearest, truth_nearest, stopping = SpeedPID(config), 0, 0, False
            while t < config.max_time:
                if (config.obstacle_demo and not dynamic_added
                        and t+1e-9 >= world.demo_spawn_time):
                    world.obstacles.append(_demo_obstacle(plan))
                    dynamic_added = True
                estimate = estimator.pose
                # 중요: 아래 경로 추종은 진실 x/y/yaw를 읽지 않는다.
                nearest, ref, _ = _closest_reference(segment, estimate.x, estimate.y, nearest)
                remaining = max(0., segment.length-ref.s)
                lateral = (-(estimate.x-ref.x)*math.sin(ref.yaw)
                           +(estimate.y-ref.y)*math.cos(ref.yaw))
                heading = wrap_angle(estimate.yaw-ref.yaw)
                curvature = math.tan(ref.steer)/world.vehicle.wheelbase
                steering = math.atan(world.vehicle.wheelbase*(curvature
                                      -1.1*segment.direction*heading-.7*lateral))
                limit = math.radians(config.max_steer_deg)
                steering = clip(steering, -limit, limit)
                stopping = stopping or remaining < .045
                target = 0. if stopping else min(config.target_speed, .85*remaining)
                measured_speed = max(0., segment.direction*wheel_meas)
                clearance = sensors.clearance(x, y, yaw, segment.direction, world)
                # [ADAS 확장] 반응 지연+제동거리+여유를 이용해 충돌 전에 개입한다.
                # 충돌 후 정지를 AEB라고 부르는 것이 아니다. 1.2 m/s² 최대 제동 가정.
                stopping_distance = .22+.25*measured_speed+measured_speed**2/(2*1.2)
                if clearance <= stopping_distance:
                    aeb_latched = True
                safety_state = "비상 제동" if aeb_latched else "거리 경고" if clearance < 1.0 else "정상"
                acceleration = pid.step(target, measured_speed, config.dt)
                if stopping or aeb_latched:
                    target = 0.
                    pid.integral = 0.
                    acceleration = -1.2 if aeb_latched else -.9
                new_speed = max(0., speed+acceleration*config.dt)
                actual_acceleration = (new_speed-speed)/config.dt
                signed_speed = segment.direction*(speed+new_speed)/2
                substeps = max(1, math.ceil(abs(signed_speed)*config.dt/.02))
                sub_dt, previous_t, previous_yaw, hit = config.dt/substeps, t, yaw, None
                for _ in range(substeps):
                    nx, ny, nyaw = _advance(x, y, yaw, signed_speed, steering,
                                            sub_dt, world.vehicle.wheelbase)
                    travelled += math.hypot(nx-x, ny-y)
                    x, y, yaw = nx, ny, nyaw
                    t += sub_dt
                    hit = collision_at(x, y, yaw, world)
                    if hit:
                        break
                speed = new_speed
                elapsed = t-previous_t
                true_angular_rate = wrap_angle(yaw-previous_yaw)/elapsed
                wheel_meas, gyro_meas = sensors.motion(signed_speed, true_angular_rate)
                gyro_yaw = wrap_angle(gyro_yaw+gyro_meas*elapsed)
                estimator.predict(wheel_meas, gyro_meas, elapsed)
                observations = sensors.landmarks(x, y, yaw, world)
                if config.use_slam:
                    for observation in observations:
                        estimator.observe(*observation)
                # 진실 기준 경로 오차는 평가·그래프용이며 제어기로 되먹이지 않는다.
                truth_nearest, truth_reference, actual_error = _closest_reference(
                    segment, x, y, truth_nearest)
                actual_heading_error = wrap_angle(yaw-truth_reference.yaw)
                new_clearance = sensors.clearance(x, y, yaw, segment.direction, world)
                if aeb_latched and speed == 0.:
                    safety_state = "AEB 정지"
                history.append(record(segment.direction, steering, target, actual_acceleration,
                                      actual_error, actual_heading_error, segment_index,
                                      new_clearance, safety_state))
                if hit:
                    collision, reason = True, "주행 중 충돌: "+hit
                    break
                if aeb_latched and speed == 0.:
                    reason = "가상 거리 센서가 위험을 감지하여 충돌 전에 AEB로 정지했습니다."
                    break
                if stopping and speed == 0.:
                    break
            if collision or aeb_latched or t >= config.max_time:
                break
        position_error = math.hypot(x-world.goal.x, y-world.goal.y)
        angle_error = abs(wrap_angle(yaw-world.goal.yaw))
        xmin, ymin, xmax, ymax = world.slot
        inside = all(xmin <= px <= xmax and ymin <= py <= ymax
                     for px, py in vehicle_corners(x, y, yaw, world.vehicle))
        success = (not collision and inside and position_error <= .15
                   and angle_error <= math.radians(5.) and speed <= .001)
        if success:
            reason = "주차 완료: 실제 위치·방향·차체 포함·정지 조건을 만족했습니다."
        elif not collision and not aeb_latched and t < config.max_time:
            reason = "추정 위치에서 주행은 끝났지만 실제 주차 완료 기준은 만족하지 못했습니다."
    estimated_map = estimator.map_estimate()
    truth_map = {point.id: point for point in world.landmarks}
    map_squared_errors = [(value["x"]-truth_map[key].x)**2+(value["y"]-truth_map[key].y)**2
                          for key, value in estimated_map.items()]
    estimate = estimator.pose
    metrics = {"position_error": math.hypot(x-world.goal.x, y-world.goal.y),
               "heading_error_deg": abs(math.degrees(wrap_angle(yaw-world.goal.yaw))),
               "parking_time": t, "collision": collision, "path_length": travelled,
               "max_path_error": max(row["path_error"] for row in history),
               "gear_changes": gear_changes,
               "pose_estimation_error": math.hypot(x-estimate.x, y-estimate.y),
               "heading_estimation_error_deg": abs(math.degrees(wrap_angle(estimate.yaw-yaw))),
               "gyro_heading_error_deg": abs(math.degrees(wrap_angle(gyro_yaw-yaw))),
               "map_rmse": math.sqrt(sum(map_squared_errors)/len(map_squared_errors))
                           if map_squared_errors else None,
               "map_landmark_count": len(estimated_map), "aeb_triggered": aeb_latched,
               "slam_update_count": estimator.update_count}
    return SimResult(success, reason, history, metrics, plan, world, estimated_map)

