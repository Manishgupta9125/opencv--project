
"""
Prototype: Real-time hand/fingertip tracking and proximity warning
Author: ChatGPT (for Arvyax internship POC) - FIXED
Requirements:
    - Python 3.8+
    - OpenCV (cv2)
    - NumPy

Description:
    - Uses classical CV (skin color segmentation in YCrCb), contour detection, convex hull
    - Finds a fingertip as the contour point farthest from the hand centroid
    - Draws a virtual rectangular object on the screen
    - Computes distance between fingertip and rectangle; classifies SAFE/WARNING/DANGER
    - Shows "DANGER DANGER" overlay when in danger state
    - Displays FPS and current state

Run:
    python hand_boundary_poc.py         # run the live demo
    python hand_boundary_poc.py test    # run built-in lightweight tests

Fixes applied in this revision:
 - Corrected "global" usage: WARNING_THRESH and DANGER_THRESH are declared global at the start of main(), avoiding the SyntaxError when keys modify them.
 - Removed scattered `global` statements inside conditional blocks and consolidated the declaration.
 - Added a small self-test for the point-to-rectangle distance helper.

Notes:
    - If segmentation fails in your lighting, try switching the skin color thresholds provided
    - Thresholds and rectangle position/size are adjustable below
"""

import cv2
import numpy as np
import time
import sys

 
FRAME_W, FRAME_H = 640, 480

RECT_W, RECT_H = 220, 140
RECT_X = (FRAME_W - RECT_W) // 2
RECT_Y = (FRAME_H - RECT_H) // 2

DANGER_THRESH = 20     
WARNING_THRESH = 80    

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


YCRCB_MIN = np.array((0, 133, 77))
YCRCB_MAX = np.array((255, 173, 127))

FLIP = True

FONT = cv2.FONT_HERSHEY_SIMPLEX


def skin_mask_ycrcb(frame_bgr):
    """Return a binary mask of skin-like regions using YCrCb color space."""
    frame_ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(frame_ycrcb, YCRCB_MIN, YCRCB_MAX)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    _, mask = cv2.threshold(mask, 40, 255, cv2.THRESH_BINARY)
    return mask


def largest_contour(mask, min_area=2000):
    """Return the largest contour from mask or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if cv2.contourArea(contours[0]) < min_area:
        return None
    return contours[0]


def fingertip_from_contour(cnt):
    """Estimate fingertip location as the contour point farthest from centroid.
    Returns (x,y) tuple and centroid (cx,cy).
    """
    M = cv2.moments(cnt)
    if M['m00'] == 0:
        return None, None
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
    centroid = (cx, cy)

    pts = cnt.reshape(-1, 2)
    dists = np.linalg.norm(pts - np.array(centroid), axis=1)
    idx = np.argmax(dists)
    fingertip = tuple(map(int, pts[idx]))
    return fingertip, centroid


def point_to_rect_distance(pt, rect):
    """Compute shortest distance from point pt to rectangle rect.
    rect = (x, y, w, h)
    If point is inside rect, return 0 (touching/inside considered DANGER).
    """
    x, y, w, h = rect
    px, py = pt
    left, top, right, bottom = x, y, x + w, y + h
    if left <= px <= right and top <= py <= bottom:
        return 0.0
    dx = max(left - px, 0, px - right)
    dy = max(top - py, 0, py - bottom)
    return float(np.hypot(dx, dy))


def draw_overlay(frame, rect, fingertip, centroid, mask, state, fps):
    x, y, w, h = rect
    color = (0, 255, 0) if state == 'SAFE' else ((0, 255, 255) if state == 'WARNING' else (0, 0, 255))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    mh, mw = 120, 160
    if frame.shape[0] >= mh + 20 and frame.shape[1] >= mw + 20:
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        small = cv2.resize(mask_rgb, (mw, mh))
        frame[10:10+mh, 10:10+mw] = small
        cv2.rectangle(frame, (10, 10), (10+mw, 10+mh), (255, 255, 255), 1)
    if fingertip is not None:
        cv2.circle(frame, fingertip, 8, (255, 0, 0), -1)
    if centroid is not None:
        cv2.circle(frame, centroid, 5, (0, 255, 255), -1)
    cv2.putText(frame, f'STATE: {state}', (10, FRAME_H - 20), FONT, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f'FPS: {fps:.1f}', (FRAME_W - 140, 20), FONT, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    if state == 'DANGER':
        
        cv2.putText(frame, 'DANGER DANGER', (FRAME_W//6, FRAME_H//2), FONT, 2.0, (0, 0, 255), 4, cv2.LINE_AA)
    return frame



def main():
   
    global WARNING_THRESH, DANGER_THRESH

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print('ERROR: Cannot open camera')
        return

    prev_time = time.time()
    fps = 0.0

    rect = (RECT_X, RECT_Y, RECT_W, RECT_H)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if FLIP:
            frame = cv2.flip(frame, 1)

        frame_proc = cv2.resize(frame, (FRAME_W, FRAME_H))
        mask = skin_mask_ycrcb(frame_proc)

        cnt = largest_contour(mask)
        fingertip = None
        centroid = None
        state = 'SAFE'

        if cnt is not None:
            epsilon = 0.01 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)

            fingertip, centroid = fingertip_from_contour(approx)

            if fingertip is not None:
                dist = point_to_rect_distance(fingertip, rect)
                if dist <= DANGER_THRESH:
                    state = 'DANGER'
                elif dist <= WARNING_THRESH:
                    state = 'WARNING'
                else:
                    state = 'SAFE'
                cv2.drawContours(frame_proc, [approx], -1, (255, 200, 0), 2)

        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

        out = draw_overlay(frame_proc, rect, fingertip, centroid, mask, state, fps)

        cv2.imshow('Hand Boundary POC', out)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        
        elif key == ord('='):
            WARNING_THRESH += 5
            print('WARNING_THRESH ->', WARNING_THRESH)
        elif key == ord('-'):
            WARNING_THRESH = max(10, WARNING_THRESH - 5)
            print('WARNING_THRESH ->', WARNING_THRESH)
        elif key == ord(']'):
            DANGER_THRESH += 2
            print('DANGER_THRESH ->', DANGER_THRESH)
        elif key == ord('['):
            DANGER_THRESH = max(2, DANGER_THRESH - 2)
            print('DANGER_THRESH ->', DANGER_THRESH)

    cap.release()
    cv2.destroyAllWindows()



def run_self_tests():
    """Run a couple of quick, deterministic tests for helper functions."""
    print('Running self-tests...')
    rect = (100, 100, 50, 50)  
    assert point_to_rect_distance((110, 110), rect) == 0.0
    
    d = point_to_rect_distance((80, 120), rect)
    assert abs(d - 20.0) < 1e-6
 
    d2 = point_to_rect_distance((80, 80), rect)
    assert abs(d2 - np.hypot(20, 20)) < 1e-6
    print('All self-tests passed.')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1].lower() in ('test', '--test'):
        run_self_tests()
    else:
        main()