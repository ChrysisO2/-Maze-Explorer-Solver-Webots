from controller import Robot
import math
import random

# ===================== CONFIG =====================
MAX_SPEED = 6.28

# --- E-PUCK geometry defaults ---
WHEEL_RADIUS = 0.0205     # meters
AXLE_LENGTH  = 0.0520     # meters

# Speeds
CRUISE = 0.70 * MAX_SPEED
SLOW   = 0.48 * MAX_SPEED
TURN_IN_PLACE = 0.60 * MAX_SPEED

# Proximity thresholds (e-puck: higher = closer)
NEAR = 115.0
VERY_NEAR = 235.0
HARD_SIDE = 330.0

# "Open corridor" detection (lower = more open)
OPEN_FRONT = 75.0
OPEN_SIDE  = 60.0

# Wall follow
SIDE_TARGET = 92.0
KP = 0.0105

# Corner escape
CORNER_SIDE = 250.0
CORNER_FRONT_MULT = 1.20
CORNER_ESCAPE_SEC = 0.55

# Stuck detect (encoder radians)
STUCK_NO_MOVE_SEC = 1.15
MIN_WHEEL_RAD_DELTA = 0.015      # rad
FORWARD_CMD_MIN = 0.35 * MAX_SPEED

# Recovery
RECOVERY_MAX_SEC = 2.2
RECOVERY_BACK_SEC = 0.33
RECOVERY_PUSH_SEC = 0.22

# ✅ Collision counting (reliable)
COLLISION_COOLDOWN_SEC = 0.7
COLLISION_STALL_SEC = 0.22
COLLISION_FRONT_MULT = 0.92
HARD_BUMP_FRONT = 0.95 * VERY_NEAR   # count bump even without stall

# Smoothness (slew limiting)
SLEW_MAX_DELTA = 0.55  # rad/s per step per wheel

# ======= YOUR WORLD COLORS =======
# Checkpoints: RED and BLUE
# Goal: GREEN
CP_RED_RGB     = (255, 0, 0)
CP_BLUE_RGB    = (0, 0, 255)
GOAL_GREEN_RGB = (0, 255, 0)

COLOR_DISTANCE_THRESHOLD = 135.0
CONFIRM_FRAMES = 6
GOAL_CONFIRM_FRAMES = 4

# ✅ NEW: prevent "early detection" when tile is just ahead
MIN_TILE_COVERAGE = 0.42      # fraction of pixels in bottom ROI that must strongly match target
DOM_PIXEL_THRESH = 18.0       # per-pixel dominance threshold

# Junction exploration memory
NODE_GRID = 0.14           # meters (quantization for node id)
THETA_BIN = math.pi / 2    # 90-degree bins (orthogonal maze)

# Turning control
TURN_TOL = math.radians(4.0)
TURN_KP = 2.6

# After choosing a junction branch, drive forward shortly to commit
COMMIT_FWD_SEC = 0.28

# Tie-breaking randomness (helps avoid oscillations)
RANDOM_TIE_PROB = 0.18


# ===================== HELPERS =====================
def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def wrap_pi(a):
    while a > math.pi:  a -= 2 * math.pi
    while a < -math.pi: a += 2 * math.pi
    return a

def color_distance(c1, c2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))

def dominance(r, g, b, target):
    # lighting-robust channel dominance
    if target == "R":
        return r - 0.6*g - 0.6*b
    if target == "G":
        return g - 0.6*r - 0.6*b
    return b - 0.6*r - 0.6*g  # "B"

def tile_target_letter(tile_name):
    if tile_name == "RED": return "R"
    if tile_name == "GREEN": return "G"
    return "B"

def classify_tile_with_coverage(cam):
    """
    Uses ONLY a bottom strip ROI (under the robot) + coverage check.
    This prevents detecting the tile early while it's still ahead.
    Returns: (tile_name or "NONE", dist, coverage)
    """
    if cam is None:
        return "NONE", 1e9, 0.0

    w, h = cam.getWidth(), cam.getHeight()
    img = cam.getImage()

    # ✅ VERY LOW ROI: mostly what is directly under the robot
    y0, y1 = int(h * 0.90), int(h * 0.99)
    x0, x1 = int(w * 0.40), int(w * 0.60)

    tr = tg = tb = cnt = 0
    # also compute coverage for each target color
    covR = covG = covB = 0

    for y in range(y0, y1):
        for x in range(x0, x1):
            r = cam.imageGetRed(img, w, x, y)
            g = cam.imageGetGreen(img, w, x, y)
            b = cam.imageGetBlue(img, w, x, y)
            tr += r; tg += g; tb += b
            cnt += 1

            if dominance(r, g, b, "R") > DOM_PIXEL_THRESH: covR += 1
            if dominance(r, g, b, "G") > DOM_PIXEL_THRESH: covG += 1
            if dominance(r, g, b, "B") > DOM_PIXEL_THRESH: covB += 1

    if cnt == 0:
        return "NONE", 1e9, 0.0

    mean_rgb = (tr // cnt, tg // cnt, tb // cnt)

    dR = color_distance(mean_rgb, CP_RED_RGB)
    dB = color_distance(mean_rgb, CP_BLUE_RGB)
    dG = color_distance(mean_rgb, GOAL_GREEN_RGB)

    tile, dist = min((("RED", dR), ("BLUE", dB), ("GREEN", dG)), key=lambda t: t[1])

    # coverage for chosen tile
    cov = (covR if tile == "RED" else (covG if tile == "GREEN" else covB)) / cnt

    # must be close in RGB AND must cover enough of the bottom ROI
    if dist <= COLOR_DISTANCE_THRESHOLD and cov >= MIN_TILE_COVERAGE:
        return tile, dist, cov

    return "NONE", dist, cov

def quant_node_id(x, y, th):
    qx = round(x / NODE_GRID) * NODE_GRID
    qy = round(y / NODE_GRID) * NODE_GRID
    qt = round(wrap_pi(th) / THETA_BIN) * THETA_BIN
    qt = wrap_pi(qt)
    return (qx, qy, qt)


# ===================== INIT =====================
robot = Robot()
timestep = int(robot.getBasicTimeStep())

left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")
left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

# Encoders
left_enc = left_motor.getPositionSensor()
right_enc = right_motor.getPositionSensor()
left_enc.enable(timestep)
right_enc.enable(timestep)

# Proximity sensors
ps = []
for i in range(8):
    s = robot.getDevice(f"ps{i}")
    s.enable(timestep)
    ps.append(s)

def prox_vals():
    return [s.getValue() for s in ps]

# Camera
camera = None
try:
    camera = robot.getDevice("camera")
    camera.enable(timestep)
except:
    camera = None

# Slew limiter state
_last_set_l = 0.0
_last_set_r = 0.0

def set_wheels(l, r):
    global _last_set_l, _last_set_r
    l = clamp(l, -MAX_SPEED, MAX_SPEED)
    r = clamp(r, -MAX_SPEED, MAX_SPEED)

    dl = clamp(l - _last_set_l, -SLEW_MAX_DELTA, SLEW_MAX_DELTA)
    dr = clamp(r - _last_set_r, -SLEW_MAX_DELTA, SLEW_MAX_DELTA)
    _last_set_l += dl
    _last_set_r += dr

    left_motor.setVelocity(_last_set_l)
    right_motor.setVelocity(_last_set_r)

def emergency_stop():
    """Immediate stop (bypasses slew limiter)."""
    global _last_set_l, _last_set_r
    _last_set_l = 0.0
    _last_set_r = 0.0
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)


# ===================== ODOMETRY =====================
x = 0.0
y = 0.0
th = 0.0

_last_lpos = left_enc.getValue()
_last_rpos = right_enc.getValue()

def update_odometry_return_wheel_rad_deltas():
    """
    Updates x,y,th using meters, but RETURNS wheel encoder deltas in radians.
    """
    global x, y, th, _last_lpos, _last_rpos

    lpos = left_enc.getValue()
    rpos = right_enc.getValue()

    dL_rad = (lpos - _last_lpos)
    dR_rad = (rpos - _last_rpos)
    _last_lpos, _last_rpos = lpos, rpos

    dL = dL_rad * WHEEL_RADIUS
    dR = dR_rad * WHEEL_RADIUS

    dC = 0.5 * (dL + dR)
    dT = (dR - dL) / AXLE_LENGTH

    th = wrap_pi(th + dT)
    x += dC * math.cos(th)
    y += dC * math.sin(th)

    return abs(dL_rad), abs(dR_rad)


# ===================== COLLISIONS / STUCK =====================
last_move_t = robot.getTime()
stall_since = None
collision_count = 0
last_collision_t = -1e9

def update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad):
    global last_move_t, stall_since, collision_count, last_collision_t

    now = robot.getTime()

    actually_moved = ((dL_rad + dR_rad) * 0.5) > MIN_WHEEL_RAD_DELTA
    commanded_forwardish = (cmd_l > FORWARD_CMD_MIN and cmd_r > FORWARD_CMD_MIN)

    if actually_moved or not commanded_forwardish:
        last_move_t = now

    if commanded_forwardish and front > HARD_BUMP_FRONT and (now - last_collision_t) > COLLISION_COOLDOWN_SEC:
        collision_count += 1
        last_collision_t = now
        stall_since = None
        return actually_moved

    front_close = front > (VERY_NEAR * COLLISION_FRONT_MULT)

    if commanded_forwardish and front_close and (not actually_moved):
        if stall_since is None:
            stall_since = now
        elif (now - stall_since) > COLLISION_STALL_SEC and (now - last_collision_t) > COLLISION_COOLDOWN_SEC:
            collision_count += 1
            last_collision_t = now
            stall_since = now
    else:
        stall_since = None

    return actually_moved


# ===================== COLOR STATE =====================
visited_red = False
visited_blue = False
done_time = None
start_time = robot.getTime()

confirm_red = 0
confirm_blue = 0
confirm_green = 0

def marker_logic():
    global visited_red, visited_blue, done_time
    global confirm_red, confirm_blue, confirm_green

    tile, dist, cov = classify_tile_with_coverage(camera)

    if tile == "RED":
        confirm_red += 1
        confirm_blue = max(0, confirm_blue - 1)
        confirm_green = max(0, confirm_green - 1)
        if confirm_red >= CONFIRM_FRAMES and not visited_red:
            visited_red = True
            confirm_red = 0
            print("[INFO] Passed RED checkpoint.")

    elif tile == "BLUE":
        confirm_blue += 1
        confirm_red = max(0, confirm_red - 1)
        confirm_green = max(0, confirm_green - 1)
        if confirm_blue >= CONFIRM_FRAMES and not visited_blue:
            visited_blue = True
            confirm_blue = 0
            print("[INFO] Passed BLUE checkpoint.")

    elif tile == "GREEN":
        confirm_green += 1
        confirm_red = max(0, confirm_red - 1)
        confirm_blue = max(0, confirm_blue - 1)
        if confirm_green >= GOAL_CONFIRM_FRAMES and visited_red and visited_blue:
            done_time = robot.getTime()
            print("[INFO] Reached GOAL (GREEN).")

    else:
        confirm_red = max(0, confirm_red - 1)
        confirm_blue = max(0, confirm_blue - 1)
        confirm_green = max(0, confirm_green - 1)


# ===================== RECOVERY / CORNER ESCAPE =====================
in_recovery = False
recovery_start = 0.0
turn_left_flag = True

in_corner_escape = False
corner_start = 0.0
corner_turn_left = True

def start_recovery(p):
    global in_recovery, recovery_start, turn_left_flag
    in_recovery = True
    recovery_start = robot.getTime()
    left_block = max(p[3], p[4], p[5])
    right_block = max(p[0], p[1], p[2])
    turn_left_flag = right_block > left_block
    if random.random() < 0.25:
        turn_left_flag = not turn_left_flag

def do_recovery(p):
    global in_recovery
    now = robot.getTime()
    t = now - recovery_start
    front = max(p[2], p[3])

    if t > RECOVERY_MAX_SEC:
        in_recovery = False
        return 0.0, 0.0

    if t < RECOVERY_BACK_SEC:
        return -0.60 * MAX_SPEED, -0.60 * MAX_SPEED

    if front > NEAR * 0.70:
        if turn_left_flag:
            return -0.25 * MAX_SPEED, +0.70 * MAX_SPEED
        else:
            return +0.70 * MAX_SPEED, -0.25 * MAX_SPEED

    if t < (RECOVERY_BACK_SEC + RECOVERY_PUSH_SEC + 0.6):
        return +0.85 * MAX_SPEED, +0.85 * MAX_SPEED

    in_recovery = False
    return 0.0, 0.0

def start_corner_escape(turn_left):
    global in_corner_escape, corner_start, corner_turn_left
    in_corner_escape = True
    corner_start = robot.getTime()
    corner_turn_left = turn_left

def do_corner_escape():
    global in_corner_escape
    now = robot.getTime()
    t = now - corner_start

    if t < 0.18:
        return True, -0.55 * MAX_SPEED, -0.55 * MAX_SPEED
    elif t < 0.43:
        if corner_turn_left:
            return True, -0.35 * MAX_SPEED, +0.80 * MAX_SPEED
        else:
            return True, +0.80 * MAX_SPEED, -0.35 * MAX_SPEED
    elif t < CORNER_ESCAPE_SEC:
        return True, +0.85 * MAX_SPEED, +0.85 * MAX_SPEED

    in_corner_escape = False
    return False, 0.0, 0.0


# ===================== EXPLORATION (Tremaux junction memory) =====================
junction_mem = {}

MODE_CORRIDOR = 0
MODE_DECIDE   = 1
MODE_TURN     = 2
MODE_COMMIT   = 3

mode = MODE_CORRIDOR
turn_target_th = 0.0
chosen_dir = "F"
commit_until = 0.0

def open_dirs(front, left_side, right_side):
    dirs = []
    if left_side < OPEN_SIDE:
        dirs.append("L")
    if front < OPEN_FRONT:
        dirs.append("F")
    if right_side < OPEN_SIDE:
        dirs.append("R")
    return dirs  # "B" always possible

def select_dir(node, avail_dirs):
    if not avail_dirs:
        return "B"

    candidates = [(d, node.get(d, 0)) for d in avail_dirs]
    minc = min(c for _, c in candidates)
    best = [d for d, c in candidates if c == minc]

    if len(best) > 1 and random.random() < RANDOM_TIE_PROB:
        random.shuffle(best)

    order = ["L", "F", "R"]
    best.sort(key=lambda d: order.index(d))
    return best[0]

def dir_to_turn_delta(d):
    if d == "F": return 0.0
    if d == "L": return +math.pi / 2
    if d == "R": return -math.pi / 2
    return math.pi

def turning_controller():
    global mode
    err = wrap_pi(turn_target_th - th)
    if abs(err) < TURN_TOL:
        mode = MODE_COMMIT
        return 0.0, 0.0
    w = clamp(TURN_KP * err, -1.0, 1.0) * TURN_IN_PLACE
    return -w, +w


# ===================== MAIN LOOP =====================
print("[INFO] Explorer running: RED -> BLUE -> GREEN, full maze exploration.")

while robot.step(timestep) != -1:
    now = robot.getTime()

    if done_time is not None:
        emergency_stop()
        total = done_time - start_time
        print("\n========== RUN SUMMARY ==========")
        print(f"Time to finish (sec): {total:.2f}")
        print(f"Collisions (count):   {collision_count}")
        print(f"Passed RED:  {visited_red}")
        print(f"Passed BLUE: {visited_blue}")
        print("=================================\n")
        break

    p = prox_vals()
    dL_rad, dR_rad = update_odometry_return_wheel_rad_deltas()

    # ✅ updated marker logic (touch-only)
    marker_logic()

    front = max(p[2], p[3])
    right_side = max(p[0], p[1])
    left_side  = max(p[4], p[5])

    if in_recovery:
        cmd_l, cmd_r = do_recovery(p)
        set_wheels(cmd_l, cmd_r)
        update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
        continue

    if in_corner_escape:
        active, cmd_l, cmd_r = do_corner_escape()
        set_wheels(cmd_l, cmd_r)
        update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
        if active:
            continue

    if right_side > HARD_SIDE:
        cmd_l, cmd_r = (-0.22 * MAX_SPEED, +0.78 * MAX_SPEED)
        set_wheels(cmd_l, cmd_r)
        update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
        continue
    if left_side > HARD_SIDE:
        cmd_l, cmd_r = (+0.78 * MAX_SPEED, -0.22 * MAX_SPEED)
        set_wheels(cmd_l, cmd_r)
        update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
        continue

    if right_side > CORNER_SIDE and front < (NEAR * CORNER_FRONT_MULT):
        start_corner_escape(True)
        continue
    if left_side > CORNER_SIDE and front < (NEAR * CORNER_FRONT_MULT):
        start_corner_escape(False)
        continue

    if front > NEAR:
        if front > VERY_NEAR:
            if p[2] > p[3]:
                cmd_l, cmd_r = (-0.58 * MAX_SPEED, +0.72 * MAX_SPEED)
            else:
                cmd_l, cmd_r = (+0.72 * MAX_SPEED, -0.58 * MAX_SPEED)
        else:
            if p[2] > p[3]:
                cmd_l, cmd_r = (0.12 * MAX_SPEED, 0.65 * MAX_SPEED)
            else:
                cmd_l, cmd_r = (0.65 * MAX_SPEED, 0.12 * MAX_SPEED)

        set_wheels(cmd_l, cmd_r)
        update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
        continue

    if (now - last_move_t) > STUCK_NO_MOVE_SEC:
        start_recovery(p)
        last_move_t = now
        continue

    avail = open_dirs(front, left_side, right_side)
    is_junction = (("L" in avail) or ("R" in avail)) and (front < NEAR * 0.85)

    if mode == MODE_CORRIDOR:
        if is_junction:
            mode = MODE_DECIDE
        else:
            base = CRUISE
            err = (right_side - SIDE_TARGET)
            steer = clamp(KP * err, -0.40, 0.40) * MAX_SPEED
            cmd_l = base - steer
            cmd_r = base + steer
            set_wheels(cmd_l, cmd_r)
            update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
            continue

    if mode == MODE_DECIDE:
        node_id = quant_node_id(x, y, th)
        if node_id not in junction_mem:
            junction_mem[node_id] = {"L": 0, "F": 0, "R": 0, "B": 0}
        node = junction_mem[node_id]

        chosen_dir = "B" if len(avail) == 0 else select_dir(node, avail)
        node[chosen_dir] = node.get(chosen_dir, 0) + 1

        turn_target_th = wrap_pi(th + dir_to_turn_delta(chosen_dir))
        mode = MODE_TURN
        set_wheels(0.0, 0.0)
        continue

    if mode == MODE_TURN:
        cmd_l, cmd_r = turning_controller()
        set_wheels(cmd_l, cmd_r)
        update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
        if mode != MODE_COMMIT:
            continue
        commit_until = now + COMMIT_FWD_SEC
        continue

    if mode == MODE_COMMIT:
        if now < commit_until:
            cmd_l, cmd_r = (SLOW, SLOW)
            set_wheels(cmd_l, cmd_r)
            update_motion_and_collisions(cmd_l, cmd_r, front, dL_rad, dR_rad)
            continue
        else:
            mode = MODE_CORRIDOR
            continue

