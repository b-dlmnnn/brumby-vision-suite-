import time
import cv2
import numpy as np


def optocalib_radiometric_fix(img_bgr):
    h, w = img_bgr.shape[:2]
    if w > 800:
        scale = 800.0 / w
        img_bgr = cv2.resize(img_bgr, (800, int(h * scale)), interpolation=cv2.INTER_AREA)

    t0 = time.perf_counter()
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_norm = clahe.apply(l)
    l_cal = cv2.addWeighted(l, 0.30, l_norm, 0.70, 0)

    calibrated_bgr = cv2.cvtColor(cv2.merge((l_cal, a, b)), cv2.COLOR_LAB2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return img_bgr, calibrated_bgr, elapsed_ms


def analyze_pasture_biomass(img_bgr):
    img_float = img_bgr.astype(np.float32) / 255.0
    B, G, R = cv2.split(img_float)
    exg = 2 * G - R - B

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)

    green_mask = exg > 0.07
    dry_mask = (~green_mask) & (b > 130) & (L > 65)
    soil_mask = (~green_mask) & (~dry_mask)

    h, w = img_bgr.shape[:2]
    total_px = float(h * w)
    green_pct = (np.sum(green_mask) / total_px) * 100.0
    dry_pct = (np.sum(dry_mask) / total_px) * 100.0
    soil_pct = (np.sum(soil_mask) / total_px) * 100.0

    est_dm_ha = int((green_pct * 32.0) + (dry_pct * 15.5) + 420)

    overlay = img_bgr.copy()
    overlay[green_mask] = (46, 160, 67)
    overlay[dry_mask] = (54, 175, 225)
    overlay[soil_mask] = (65, 85, 125)
    vis_bgr = cv2.addWeighted(img_bgr, 0.42, overlay, 0.58, 0)

    return vis_bgr, green_pct, dry_pct, soil_pct, est_dm_ha


def analyze_water_trough(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    lower_water = np.array((75, 45, 35))
    upper_water = np.array((135, 255, 255))
    water_mask = cv2.inRange(hsv, lower_water, upper_water)

    kernel = np.ones((5, 5), np.uint8)
    water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)

    h, w = img_bgr.shape[:2]
    roi_area = float((h * 0.50) * (w * 0.50))
    water_px = np.sum(water_mask > 0)
    fill_pct = min(100.0, max(0.0, (water_px / roi_area) * 100.0))

    if water_px > 60:
        mean_a = np.mean(lab[:, :, 1][water_mask > 0])
        algae_risk = "Algae Alert" if mean_a < 121 else ("Moderate" if mean_a < 125 else "Clean Water")
    else:
        algae_risk = "Empty Trough"

    vis = img_bgr.copy()
    contours, _ = cv2.findContours(water_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 215, 255), 3)
    return vis, fill_pct, algae_risk


def generate_sample_pasture():
    np.random.seed(42)
    h, w = 400, 600
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (48, 122, 46)
    noise = np.random.randint(-26, 26, (h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    for _ in range(45):
        cx, cy = np.random.randint(0, w), np.random.randint(0, h)
        rx, ry = np.random.randint(14, 42), np.random.randint(10, 28)
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (70, 148, 175), -1)

    for _ in range(18):
        cx, cy = np.random.randint(0, w), np.random.randint(0, h)
        rx, ry = np.random.randint(10, 25), np.random.randint(8, 20)
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (68, 88, 118), -1)

    img = cv2.GaussianBlur(img, (5, 5), 0)
    shadow_mask = np.ones((h, w), dtype=np.float32)
    pts = np.array([(0, 0), (int(w * 0.68), 0), (int(w * 0.32), h), (0, h)], dtype=np.int32)
    cv2.fillPoly(shadow_mask, [pts], 0.40)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (55, 55), 0)
    for c in range(3):
        img[:, :, c] = (img[:, :, c] * shadow_mask).astype(np.uint8)
    return img


def generate_sample_trough(low_water=False):
    np.random.seed(7)
    h, w = 400, 600
    img = np.full((h, w, 3), (78, 124, 142), dtype=np.uint8)
    noise = np.random.randint(-18, 18, (h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cv2.rectangle(img, (130, 85), (470, 315), (165, 170, 175), -1)
    cv2.rectangle(img, (145, 100), (455, 300), (85, 90, 95), -1)
    if low_water:
        cv2.rectangle(img, (155, 240), (445, 292), (145, 115, 45), -1)
    else:
        cv2.rectangle(img, (155, 110), (445, 292), (175, 130, 40), -1)
    return img
def analyze_gate_status(gate_open=True):
    np.random.seed(12)
    h, w = 400, 600
    img = np.full((h, w, 3), (62, 105, 58), dtype=np.uint8)
    noise = np.random.randint(-18, 18, (h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Dirt track passing through gate
    cv2.rectangle(img, (210, 0), (390, h), (95, 118, 140), -1)
    # Fence posts (left & right)
    cv2.line(img, (0, 200), (205, 200), (180, 185, 190), 6)
    cv2.line(img, (395, 200), (w, 200), (180, 185, 190), 6)
    cv2.circle(img, (205, 200), 10, (210, 215, 220), -1)
    cv2.circle(img, (395, 200), 10, (210, 215, 220), -1)

    vis = img.copy()
    if gate_open:
        # Gate swung open at 65 degrees
        cv2.line(img, (205, 200), (285, 65), (220, 225, 230), 7)
        cv2.line(vis, (205, 200), (285, 65), (0, 140, 255), 8)
        cv2.rectangle(vis, (195, 55), (405, 215), (0, 140, 255), 2)
        status = "OPEN (Alert)"
        angle = 65.0
    else:
        # Gate closed straight across track
        cv2.line(img, (205, 200), (395, 200), (220, 225, 230), 7)
        cv2.line(vis, (205, 200), (395, 200), (80, 220, 100), 8)
        cv2.rectangle(vis, (195, 180), (405, 220), (80, 220, 100), 2)
        status = "CLOSED (Secure)"
        angle = 0.0

    return img, vis, status, angle
def analyze_gate_status(gate_open=True):
    np.random.seed(12)
    h, w = 400, 600
    img = np.full((h, w, 3), (62, 105, 58), dtype=np.uint8)
    noise = np.random.randint(-18, 18, (h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cv2.rectangle(img, (210, 0), (390, h), (95, 118, 140), -1)
    cv2.line(img, (0, 200), (205, 200), (180, 185, 190), 6)
    cv2.line(img, (395, 200), (w, 200), (180, 185, 190), 6)
    cv2.circle(img, (205, 200), 10, (210, 215, 220), -1)
    cv2.circle(img, (395, 200), 10, (210, 215, 220), -1)

    vis = img.copy()
    if gate_open:
        cv2.line(img, (205, 200), (285, 65), (220, 225, 230), 7)
        cv2.line(vis, (205, 200), (285, 65), (0, 140, 255), 8)
        cv2.rectangle(vis, (195, 55), (405, 215), (0, 140, 255), 2)
        return img, vis, "OPEN (Alert)", 65.0

    cv2.line(img, (205, 200), (395, 200), (220, 225, 230), 7)
    cv2.line(vis, (205, 200), (395, 200), (80, 220, 100), 8)
    cv2.rectangle(vis, (195, 180), (405, 220), (80, 220, 100), 2)
    return img, vis, "CLOSED (Secure)", 0.0
def analyze_herd_and_rl(seed_val=10):
    np.random.seed(seed_val)
    h, w = 400, 600
    img = np.full((h, w, 3), (46, 108, 44), dtype=np.uint8)
    noise = np.random.randint(-22, 22, (h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)

    # Generate main cattle herd cluster (24 healthy cattle)
    cx_herd, cy_herd = 310, 220
    cattle_pts = []
    for _ in range(24):
        px = int(np.random.normal(cx_herd, 48))
        py = int(np.random.normal(cy_herd, 36))
        cattle_pts.append((px, py))
        cv2.ellipse(img, (px, py), (9, 5), np.random.randint(0, 180), 0, 360, (45, 55, 85), -1)

    # Generate 1 lagging / sick animal isolated from herd
    sick_pt = (115, 310)
    cv2.ellipse(img, sick_pt, (9, 5), 25, 0, 360, (40, 50, 80), -1)

    vis = img.copy()
    # Draw healthy herd detections (Green)
    for (px, py) in cattle_pts:
        cv2.rectangle(vis, (px - 11, py - 8), (px + 11, py + 8), (80, 220, 100), 1)

    # Highlight sick/lagging animal (Red Alert)
    cv2.rectangle(vis, (sick_pt[0] - 14, sick_pt[1] - 11), (sick_pt[0] + 14, sick_pt[1] + 11), (60, 70, 255), 2)
    cv2.putText(vis, "HEALTH/LAG ALERT", (sick_pt[0] - 45, sick_pt[1] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 90, 255), 1)

    # Target Gate & RL Herding Vector Math
    gate_pt = (520, 95)
    cv2.circle(vis, gate_pt, 12, (0, 200, 255), 2)
    cv2.putText(vis, "TARGET GATE", (465, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1)

    # Centroid & RL Repulsion/Drive Vector
    cv2.circle(vis, (cx_herd, cy_herd), 6, (255, 255, 255), -1)
    cv2.arrowedLine(vis, (cx_herd, cy_herd), gate_pt, (0, 215, 255), 2, tipLength=0.08)

    # Euclidean drift distance of sick animal from herd centroid
    drift_m = round(np.hypot(cx_herd - sick_pt[0], cy_herd - sick_pt[1]) * 0.25, 1)
    rl_reward = round(0.94 - (drift_m * 0.002), 3)

    return img, vis, len(cattle_pts) + 1, drift_m, rl_reward
