import cv2
import mediapipe as mp
import time
import math
import random

# Config
THRESH = 0.22
MIN_FRAMES = 2
MAX_FRAMES = 4
COOLDOWN = 3
ear_smooth = None
EAR_ALPHA = 0.4

BULLET_SPEED = 24
ENEMY_SPEED = 3

BULLET_R = 10
ENEMY_R = 22

SPAWN_EVERY = 30
SHIP_Y_OFFSET = 60
SMOOTHING = 0.2
MIRROR = True

# FaceMesh landmark indices
L_TOP, L_BOTTOM, L_LCORNER, L_RCORNER = 159, 145, 33, 133
R_TOP, R_BOTTOM, R_LCORNER, R_RCORNER = 386, 374, 362, 263
NOSE_TIP = 1
SHIP_TARGET_W, SHIP_TARGET_H = 300, 120
ENEMY_TARGET_D = ENEMY_R * 5
BULLET_TARGET_D = BULLET_R * 4

ship_img = cv2.imread("ship.png", cv2.IMREAD_UNCHANGED)
enemy_img = cv2.imread("enemy.png", cv2.IMREAD_UNCHANGED)
bullet_img = cv2.imread("bullet.png", cv2.IMREAD_UNCHANGED)

print("ship:", ship_img.shape)
print("enemy:", enemy_img.shape)
print("bullet:", bullet_img.shape)

ship_scale = min(
    SHIP_TARGET_W / ship_img.shape[1],
    SHIP_TARGET_H / ship_img.shape[0]
)

enemy_scale = ENEMY_TARGET_D / enemy_img.shape[0]
bullet_scale = BULLET_TARGET_D / bullet_img.shape[0]

# Helpers
def draw_centered_text(frame, text, y, scale, thickness, color):
    (tw, th), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x = (w - tw) // 2
    cv2.putText(
        frame, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness
    )

def ui_panel(frame, x, y, w, h, alpha=0.35):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

def draw_sprite(frame, sprite, x, y, scale=1.0):
    if sprite.shape[2] == 3:
        bgr = sprite
        alpha = 255 * (sprite[:, :, :1] * 0 + 1)
        sprite = cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], alpha])

    h0, w0 = sprite.shape[:2]
    sw, sh = max(1, int(w0 * scale)), max(1, int(h0 * scale))
    sprite = cv2.resize(sprite, (sw, sh), interpolation=cv2.INTER_AREA)

    x1 = int(x - sw // 2)
    y1 = int(y - sh // 2)
    x2 = x1 + sw
    y2 = y1 + sh

    fx1 = max(0, x1)
    fy1 = max(0, y1)
    fx2 = min(frame.shape[1], x2)
    fy2 = min(frame.shape[0], y2)
    if fx1 >= fx2 or fy1 >= fy2:
        return

    sx1 = fx1 - x1
    sy1 = fy1 - y1
    sx2 = sx1 + (fx2 - fx1)
    sy2 = sy1 + (fy2 - fy1)

    crop = sprite[sy1:sy2, sx1:sx2]
    overlay = crop[:, :, :3].astype(float)
    alpha = crop[:, :, 3:4].astype(float) / 255.0

    roi = frame[fy1:fy2, fx1:fx2].astype(float)
    frame[fy1:fy2, fx1:fx2] = ((1 - alpha) * roi + alpha * overlay).astype("uint8")

def px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def compute_ear(face, w, h):
    def eye(top, bottom, lc, rc):
        v = math.dist(px(top, w, h), px(bottom, w, h))
        hdist = max(math.dist(px(lc, w, h), px(rc, w, h)), 1e-6)
        return v / hdist

    ear1 = eye(face.landmark[L_TOP], face.landmark[L_BOTTOM],
               face.landmark[L_LCORNER], face.landmark[L_RCORNER])
    ear2 = eye(face.landmark[R_TOP], face.landmark[R_BOTTOM],
               face.landmark[R_LCORNER], face.landmark[R_RCORNER])
    return (ear1 + ear2) / 2

def circle_hit(ax, ay, ar, bx, by, br):
    return (ax - bx) ** 2 + (ay - by) ** 2 <= (ar + br) ** 2

def reset_game(w, h):
    return w // 2, h - SHIP_Y_OFFSET, [], [], 0, 3, 0

# Main
cap = cv2.VideoCapture(0)
mpFaceMesh = mp.solutions.face_mesh
face_mesh = mpFaceMesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

pTime = time.time()
closed_frames = cooldown_frames = blink_count = 0
ship_x = ship_y = 0
bullets = enemies = []
score = lives = frame_i = 0
initialized = game_over = False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    if MIRROR:
        frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]
    if not initialized:
        ship_x, ship_y, bullets, enemies, score, lives, frame_i = reset_game(w, h)
        initialized = True

    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    fire = False
    ear = None

    if results.multi_face_landmarks and not game_over:
        face = results.multi_face_landmarks[0]
        nose_x, _ = px(face.landmark[NOSE_TIP], w, h)
        ship_x = int((1 - SMOOTHING) * ship_x + SMOOTHING * nose_x)
        ship_x = max(30, min(w - 30, ship_x))

        ear = compute_ear(face, w, h)
        if ear_smooth is None:
            ear_smooth = ear
        else:
            ear_smooth = EAR_ALPHA * ear + (1 - EAR_ALPHA) * ear_smooth

        if cooldown_frames > 0:
            cooldown_frames -= 1
        if ear_smooth < THRESH:
            closed_frames += 1
        else:
            if cooldown_frames == 0 and MIN_FRAMES <= closed_frames <= MAX_FRAMES:
                blink_count += 1
                fire = True
                cooldown_frames = COOLDOWN
            closed_frames = 0

    if not game_over:
        ship_y = h - SHIP_Y_OFFSET
        if fire:
            bullets.append({"x": ship_x, "y": ship_y})

        frame_i += 1
        if frame_i % SPAWN_EVERY == 0:
            enemies.append({"x": random.randint(50, w - 50), "y": -ENEMY_R})

        for b in bullets:
            b["y"] -= BULLET_SPEED
        bullets = [b for b in bullets if b["y"] > -20]

        for e in enemies:
            e["y"] += ENEMY_SPEED

        new_enemies, used_bullets = [], set()
        for e in enemies:
            hit = False
            for i, b in enumerate(bullets):
                if i not in used_bullets and circle_hit(e["x"], e["y"], ENEMY_R, b["x"], b["y"], BULLET_R):
                    hit = True
                    used_bullets.add(i)
                    score += 1
                    break
            if not hit:
                new_enemies.append(e)

        enemies = new_enemies
        bullets = [b for i, b in enumerate(bullets) if i not in used_bullets]

        enemies = [e for e in enemies if not (e["y"] > h + ENEMY_R and (lives := lives - 1))]
        if lives <= 0:
            game_over = True

    # Draw
    draw_sprite(frame, ship_img, ship_x, ship_y, ship_scale)
    for b in bullets:
        draw_sprite(frame, bullet_img, b["x"], b["y"], bullet_scale)
    for e in enemies:
        draw_sprite(frame, enemy_img, e["x"], e["y"], enemy_scale)

    ui_panel(frame, 15, 15, 300, 90, alpha=0.35)

    cv2.putText(frame, f"Score: {score}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.putText(frame, f"Lives: {'<3 ' * lives}", (30, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 225), 2)

    if game_over:

        ui_panel(frame, 0, 0, w, h, alpha=0.55)
        base_y = h // 2
        draw_centered_text(frame, "GAME OVER", base_y - 30, 2.2, 5, (0, 0, 225))
        draw_centered_text(frame, f"Score: {score}", base_y + 20, 1.2, 3, (255, 255, 255))
        draw_centered_text(frame, "Press R to Restart", base_y + 65, 0.9, 2, (220, 220, 220))

    cv2.imshow("Blink to Shoot", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("r"):
        ship_x, ship_y, bullets, enemies, score, lives, frame_i = reset_game(w, h)
        closed_frames = cooldown_frames = blink_count = 0
        game_over = False

cap.release()
cv2.destroyAllWindows()
