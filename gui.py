import pygame
import time
import numpy as np
from simulator import (
    destroy,
    compute_fft,
    score_time_crystal,
    build_floquet,
    Simulator,
    compute_wigner_numba,
    compute_wigner_mixed_from_full_psi,
    expm,
    USE_NUMBA
    )

import random
import sys

pygame.init()
FONT = pygame.font.SysFont('Sans', 16)
SML = pygame.font.SysFont('Sans', 13)

WIDTH, HEIGHT = 1100, 720
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption('Photonic Qudit based Time Crystals Simulator')
clock = pygame.time.Clock()

# Colors
BG = (15, 10, 35)
CARD = (30, 30, 45)
PLOT_BG = (18, 10, 50)
TEXT = (230, 230, 230)
GRID = (90, 90, 110)
LINE = (255, 204, 0)
ACCENT = (180, 60, 200)
BUTTON_IDLE = (85, 110, 140)
BUTTON_HOVER = (120, 140, 170)
SLIDER_BG = (70, 70, 90)
SLIDER_FG = (190, 180, 60)

# Layout rects
REC_TIME = pygame.Rect(20, 20, 740, 260)
REC_WIGNER = pygame.Rect(780, 20, 300, 260)
REC_FFT = pygame.Rect(20, 300, 1060, 160)
REC_INFO = pygame.Rect(20, 640, 1060, 70)
REC_CONTROL = pygame.Rect(20, 480, 1060, 150)

sim = Simulator()

################### WIDGETS #######################

class Slider:
    def __init__(self, rect, minv, maxv, val, label, integer=False):
        self.rect = pygame.Rect(rect)
        self.min = minv; self.max = maxv
        self.val = val; self.label = label
        self.integer = integer
        self.drag = False
        self.handle_x = self.value_to_x()
    def value_to_x(self):
        rel = (self.val - self.min) / (self.max - self.min)
        return int(self.rect.x + rel * self.rect.w)
    def x_to_value(self, x):
        rel = (x - self.rect.x) / self.rect.w
        v = self.min + rel * (self.max - self.min)
        if self.integer: return int(round(max(self.min, min(self.max, v))))
        return max(self.min, min(self.max, v))
    def draw(self, surf):
        pygame.draw.rect(surf, SLIDER_BG, self.rect, border_radius=6)
        y = self.rect.centery
        pygame.draw.line(surf, (140,140,140), (self.rect.x, y), (self.rect.right, y), 6)
        pygame.draw.circle(surf, SLIDER_FG, (self.handle_x, y), 8)
        label = f"{self.label}: {self.val}" if self.integer else f"{self.label}: {self.val:.4f}"
        surf.blit(SML.render(label, True, TEXT), (self.rect.x, self.rect.y - 18))
    def handle(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.rect.collidepoint(event.pos):
                self.drag = True
        elif event.type == pygame.MOUSEBUTTONUP:
            self.drag = False
        elif event.type == pygame.MOUSEMOTION and self.drag:
            self.handle_x = max(self.rect.x, min(self.rect.right, event.pos[0]))
            self.val = self.x_to_value(self.handle_x)
            self.handle_x = self.value_to_x()
            return True
        return False

class Button:
    def __init__(self, rect, text, cb):
        self.rect = pygame.Rect(rect); self.text = text; self.cb = cb; self.hover = False
    def draw(self, surf):
        color = BUTTON_HOVER if self.hover else BUTTON_IDLE
        pygame.draw.rect(surf, color, self.rect, border_radius=8)
        surf.blit(SML.render(self.text, True, (10,10,10)), (self.rect.x + 8, self.rect.y + 6))
    def handle(self, event):
        self.hover = self.rect.collidepoint(pygame.mouse.get_pos())
        if event.type == pygame.MOUSEBUTTONDOWN and self.rect.collidepoint(event.pos):
            self.cb()

s_K = Slider((40, 500, 220, 18), 0.0, 8.0,  sim.K, 'K')
s_chi = Slider((280, 500, 220, 18), 0.0, 0.6, sim.chi, 'chi')
s_T = Slider((520, 500, 220, 18), 0.3, 2.0, sim.T, 'T')
s_d = Slider((760, 500, 120, 18), 6, 20, sim.d, 'd', integer=True)

s_wx = Slider((40, 560, 220, 18), 24, 150, sim.WIGNER_NX, 'Wigner NX', integer=True)
s_wy = Slider((280, 560, 220, 18), 24, 150, sim.WIGNER_NY, 'Wigner NY', integer=True)
s_J = Slider((520, 560, 220, 18), 0.0, 1.5, sim.J, 'J (couple)')

sliders = [s_K, s_chi, s_T, s_d, s_wx, s_wy, s_J]

# Buttons
def apply_params():
    sim.K = float(s_K.val)
    sim.chi = float(s_chi.val)
    sim.T = float(s_T.val)
    sim.d = int(s_d.val)
    sim.J = float(s_J.val)
    sim.WIGNER_NX = int(s_wx.val)
    sim.WIGNER_NY = int(s_wy.val)
    sim.reset_and_build()
    precompute_wigner_grid()
    sim.running = True
    print("Applied params:", sim.mode, sim.d, sim.K, sim.chi, sim.T, sim.J)

def preset_time_crystal():
    s_K.val = 4.5; s_K.handle_x = s_K.value_to_x()
    s_chi.val = 0.12; s_chi.handle_x = s_chi.value_to_x()
    s_T.val = 1.0; s_T.handle_x = s_T.value_to_x()
    s_d.val = 12; s_d.handle_x = s_d.value_to_x()
    s_wx.val = 48; s_wx.handle_x = s_wx.value_to_x()
    s_wy.val = 48; s_wy.handle_x = s_wy.value_to_x()
    s_J.val = 0.08; s_J.handle_x = s_J.value_to_x()
    apply_params()

def toggle_mode():
    sim.mode = 'coupled' if sim.mode == 'single' else 'single'
    sim.reset_and_build()
    precompute_wigner_grid()

def search_time_crystal_button():
    candidates = run_randomized_search(samples=18, steps_per_candidate=100)
    if candidates:
        top = candidates[0]
        s_K.val, s_chi.val, s_T.val, s_d.val, s_J.val = top['K'], top['chi'], top['T'], top['d'], top['J']
        for s in sliders: s.handle_x = s.value_to_x()
        print("Top candidate:", top)

btn_apply = Button((800, 540, 110, 28), 'APPLY', apply_params)
btn_preset = Button((800, 580, 110, 26), 'Preset TC', preset_time_crystal)
btn_toggle = Button((920, 540, 110, 28), 'Toggle Mode', toggle_mode)
btn_search = Button((920, 580, 110, 26), 'Search TC', search_time_crystal_button)

buttons = [btn_apply, btn_preset, btn_toggle, btn_search]

############## PRECOMPILING WIGNER ######################
def precompute_wigner_grid():
    nx = int(sim.WIGNER_NX); ny = int(sim.WIGNER_NY); d = int(sim.d)
    a = destroy(d)
    span = max(3.0, 1.8 * np.sqrt(max(1.0, d)))
    xvec = np.linspace(-span, span, nx)
    pvec = np.linspace(-span, span, ny)
    alphas = np.empty((ny, nx), dtype=complex)
    for iy, p in enumerate(pvec):
        for ix, x in enumerate(xvec):
            alphas[iy, ix] = (x + 1j * p) / np.sqrt(2.0)
    D_dag = np.zeros((ny, nx, d, d), dtype=complex)
    for iy in range(ny):
        for ix in range(nx):
            alpha = alphas[iy, ix]
            Kmat = alpha * a.conj().T - alpha.conj() * a
            D_dag[iy, ix] = expm(-Kmat)
    sim.wigner_grid = {'xvec': xvec, 'pvec': pvec, 'alphas': alphas, 'span': span}
    sim.D_dag_mats = D_dag
    sim.parity = np.array([(-1)**n for n in range(d)], dtype=float)
    sim.wigner_cache = None
    print(f"Wigner grid precomputed: {nx}x{ny}, span={span:.2f}")

# Running initial precompute
precompute_wigner_grid()

def draw_time_series(rect):
    pygame.draw.rect(screen, PLOT_BG, rect, border_radius=6)
    gx, gy = rect.topleft; w, h = rect.size
    # grid
    for i in range(1, 8):
        pygame.draw.line(screen, GRID, (gx + i*w//8, gy), (gx + i*w//8, gy + h), 1)
    if len(sim.xs) < 2:
        screen.blit(SML.render("Run the simulator (SPACE to toggle).", True, TEXT), (gx + 8, gy + 8))
        return
    arr = np.array(sim.xs[-800:])
    minv, maxv = arr.min(), arr.max()
    if np.isclose(minv, maxv):
        minv -= 0.5; maxv += 0.5
    pad = 0.1 * max(1.0, maxv - minv)
    minv -= pad; maxv += pad
    L = len(arr)
    pts = []
    for i, v in enumerate(arr):
        x = gx + int(i / max(1, L-1) * (w-1))
        y = gy + h - int((v - minv) / (maxv - minv) * (h-1))
        pts.append((x,y))
    if len(pts) > 1:
        pygame.draw.lines(screen, LINE, False, pts, 2)

def draw_wigner(rect):
    pygame.draw.rect(screen, PLOT_BG, rect, border_radius=6)
    gx, gy = rect.topleft; w, h = rect.size
    psi_snapshot = sim.history_psi[-1] if sim.history_psi else sim.psi
    if psi_snapshot is None:
        screen.blit(SML.render("No state", True, TEXT), (gx + 8, gy + 8)); return
    now = time.time()
    if sim.wigner_cache is not None and (now - sim.last_wigner_time) < 1.0 / max(1, sim.WIGNER_FPS):
        screen.blit(sim.wigner_cache, (gx, gy))
        return
    if sim.mode == 'single':
        W = compute_wigner_numba(sim.D_dag_mats, psi_snapshot, sim.parity)
    else:
        W = compute_wigner_mixed_from_full_psi(psi_snapshot, sim.D_dag_mats, sim.parity)
    if W is None:
        screen.blit(SML.render("Wigner compute missing", True, TEXT), (gx + 8, gy + 8)); return
    vmax = np.max(W); vmin = np.min(W)
    lim = max(abs(vmin), abs(vmax), 1e-6); vmin, vmax = -lim, lim
    ny, nx = W.shape
    px_w = w / nx; px_h = h / ny
    surf = pygame.Surface((w, h))
    for iy in range(ny):
        for ix in range(nx):
            val = W[iy, ix]
            t = (val - vmin) / (vmax - vmin)
            t = max(0.0, min(1.0, t))
            neg = (20, 40, 140)
            pos = (240, 180, 30)
            r = int(neg[0] * (1 - t) + pos[0] * t)
            g = int(neg[1] * (1 - t) + pos[1] * t)
            b = int(neg[2] * (1 - t) + pos[2] * t)
            rx = int(ix * px_w); ry = int((ny - 1 - iy) * px_h)
            surf.fill((r,g,b), rect=pygame.Rect(rx, ry, int(np.ceil(px_w)), int(np.ceil(px_h))))
    surf.blit(SML.render("Wigner (mode 0)", True, TEXT), (6, 4))
    span = sim.wigner_grid['span'] if sim.wigner_grid else 0.0
    surf.blit(SML.render(f"Span ±{span:.2f}", True, TEXT), (6, h - 18))
    sim.wigner_cache = surf
    sim.last_wigner_time = now
    screen.blit(surf, (gx, gy))

def draw_fft(rect):
    pygame.draw.rect(screen, PLOT_BG, rect, border_radius=6)
    gx, gy = rect.topleft; w, h = rect.size
    freqs, mags = compute_fft(sim.xs, sim.T)
    if freqs.size == 0:
        screen.blit(SML.render("FFT: need more samples", True, TEXT), (gx + 8, gy + 8)); return
    mags_plot = mags / (np.max(mags) + 1e-12)
    N = len(mags_plot)
    pts = []
    for i in range(N):
        x = gx + int(i / max(1, N-1) * (w-1))
        y = gy + h - int(mags_plot[i] * (h-1))
        pts.append((x,y))
    pygame.draw.lines(screen, ACCENT, False, pts, 2)
    fund_idx = np.argmax(mags)
    sub_idx = np.argmin(np.abs(freqs - 0.5))
    x_fund = gx + int(fund_idx / max(1, N-1) * (w-1))
    x_sub = gx + int(sub_idx / max(1, N-1) * (w-1))
    pygame.draw.line(screen, (220,220,220), (x_fund, gy), (x_fund, gy + h), 1)
    pygame.draw.line(screen, (220,120,120), (x_sub, gy), (x_sub, gy + h), 1)
    screen.blit(SML.render(f"Dominant freq (cycles/period): {freqs[fund_idx]:.3f}", True, TEXT), (gx + 8, gy + 6))
    score = 0.0
    if len(sim.xs) > 8:
        score = score_time_crystal(sim.xs, sim.T)
    screen.blit(SML.render(f"Subharmonic ratio (sub/fund): {score:.4f}", True, TEXT), (gx + 8, gy + 26))

def draw_info(rect):
    pygame.draw.rect(screen, CARD, rect, border_radius=6)
    gx, gy = rect.topleft
    screen.blit(SML.render(f"Mode: {sim.mode}   d={sim.d}   K={sim.K:.3f}   chi={sim.chi:.3f}   T={sim.T:.3f}   J={sim.J:.3f}", True, TEXT), (gx + 8, gy + 8))
    screen.blit(SML.render(f"Periods: {sim.time_index}   Wigner FPS target: {sim.WIGNER_FPS}   Numba: {'ON' if USE_NUMBA else 'OFF'}", True, TEXT), (gx + 8, gy + 30))

def run_randomized_search(samples=20, steps_per_candidate=120):
    results = []
    base_mode = sim.mode
    for _ in range(samples):
        cand = {
            'mode': base_mode,
            'd': random.choice([8, 10, 12, 14]),
            'K': random.uniform(0.8, 6.0),
            'chi': random.uniform(0.02, 0.4),
            'T': random.uniform(0.7, 1.4),
            'J': random.uniform(0.0, 1.0)
        }
        U, aops, nops, dim = build_floquet(cand['mode'], cand['d'], cand['chi'], cand['K'], sim.t_kick, cand['T'], cand['J'])
        if cand['mode'] == 'single':
            psi = np.zeros((dim,), dtype=complex); psi[2] = 1.0; psi[4] = 1.0; psi /= np.linalg.norm(psi)
        else:
            psi = np.zeros((dim,), dtype=complex)
            idx = lambda i, j: i * cand['d'] + j
            psi[idx(2,2)], psi[idx(4,1)] = 1.0, 1.0
            psi /= np.linalg.norm(psi)
        xs = []
        psi_tmp = psi.copy()
        for _ in range(steps_per_candidate):
            Xop = (aops[0] + aops[0].conj().T) / np.sqrt(2.0)
            xs.append(np.vdot(psi_tmp, (Xop @ psi_tmp)).real)
            psi_tmp = U @ psi_tmp
        score = score_time_crystal(xs, cand['T'])
        cand['score'] = score
        results.append(cand)
    results.sort(key=lambda c: c['score'], reverse=True)
    return results

############# MAIN LOOP ###############################
def main_loop():
    step_interval = 0.03
    last_step_time = time.time()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    sim.running = not sim.running
                if event.key == pygame.K_r:
                    sim.reset_and_build()
                    precompute_wigner_grid()
            for s in sliders:
                s.handle(event)
            for b in buttons:
                b.handle(event)

        # Update sim live labels (values copied from sliders; applied when user clicks APPLY)
        sim.K = float(s_K.val); sim.chi = float(s_chi.val); sim.T = float(s_T.val)
        sim.d = int(s_d.val); sim.J = float(s_J.val)
        sim.WIGNER_NX = int(s_wx.val); sim.WIGNER_NY = int(s_wy.val)

        # step simulation
        if sim.running and (time.time() - last_step_time >= step_interval):
            sim.step_one_period()
            last_step_time = time.time()

        # draw
        screen.fill(BG)
        draw_time_series(REC_TIME)
        draw_wigner(REC_WIGNER)
        draw_fft(REC_FFT)
        draw_info(REC_INFO)

        # control panel background
        pygame.draw.rect(screen, CARD, REC_CONTROL, border_radius=6)
        # draw slider labels + sliders
        for s in sliders:
            s.draw(screen)
        # draw buttons
        for b in buttons:
            b.draw(screen)

        screen.blit(SML.render("SPACE: play/pause   R: reset   Click APPLY to commit sliders", True, TEXT), (20, HEIGHT - 24))

        pygame.display.flip()
        clock.tick(60)