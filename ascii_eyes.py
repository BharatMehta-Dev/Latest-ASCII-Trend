"""ASCII photo/video art: particles assemble into a detailed image.

Run:      python ascii_eyes.py eyes.jpg
Keys:     SPACE = replay the intro, ESC = quit
"""
import sys
import cv2
import numpy as np
import pygame

CHARS = " .,:;irsXA253hMHGS#9B&@"  # dark -> bright
COLS = 240                # character density close to the reference image
CELL_W, CELL_H = 8, 12    # size of one character cell in pixels
INTRO = 1.5               # seconds for particles to assemble
SCATTER_STAGGER = 0.15    # fraction of the intro used to stagger particle starts
PARTICLE_GROUP = 2        # move 2x2 character cells as one sprite
MAX_FRAMES = 600
BACKGROUND = (22, 19, 17)


def load_media_frames(path, cols):
    raw = []
    color_frames = []

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is not None:
        h, w = image.shape[:2]
        rows = max(1, round(cols * h / w * CELL_W / CELL_H))
        resized = cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        color_frames.append(rgb)
        raw.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        fps = 30
    else:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f"Error: could not open image or video '{path}'")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30
        while len(raw) < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rows = max(1, round(cols * h / w * CELL_W / CELL_H))
            resized = cv2.resize(frame, (cols, rows), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            color_frames.append(rgb)
            raw.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        cap.release()

    if not raw:
        sys.exit(f"Error: could not read any frames from '{path}'")

    # Keep one contrast range across the input so video doesn't flicker.
    stack = np.stack(raw).astype(np.float32)
    lo, hi = np.percentile(stack, 2), np.percentile(stack, 98)
    norm = np.clip((stack - lo) / max(hi - lo, 1), 0, 1) ** 1.1
    colors = np.stack(color_frames)
    return (norm * (len(CHARS) - 1)).astype(np.int16), colors, fps


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "eyes.jpg"
    print("Loading and processing image/video...")
    frames, colors, fps = load_media_frames(path, COLS)
    rows, cols = frames.shape[1:]
    W, H = cols * CELL_W, rows * CELL_H

    pygame.init()
    screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.FULLSCREEN)
    pygame.display.set_caption("ASCII eyes")
    font = pygame.font.SysFont("consolas,couriernew,monospace", 10, bold=True)
    glyph_cache = {}

    rng = np.random.default_rng()

    def prepare_frame(index, build_particles=True):
        chars = frames[index].ravel()
        frame_colors = colors[index].reshape(-1, 3)
        glyphs = [None] * len(chars)
        final_blits = []
        for i in np.flatnonzero(chars):
            char_index = int(chars[i])
            color = tuple((int(channel * 0.9) >> 4) * 17 for channel in frame_colors[i])
            key = (char_index, color)
            glyph = glyph_cache.get(key)
            if glyph is None:
                glyph = font.render(CHARS[char_index], True, color)
                glyph_cache[key] = glyph
            glyphs[i] = glyph
            final_blits.append((glyph, ((i % cols) * CELL_W, (i // cols) * CELL_H)))

        assembled = pygame.Surface((W, H))
        assembled.fill(BACKGROUND)
        assembled.blits(final_blits, False)
        if not build_particles:
            return None, None, assembled

        particles = []
        particle_home = []
        tile_w = CELL_W * PARTICLE_GROUP
        tile_h = CELL_H * PARTICLE_GROUP
        for tile_y in range(0, rows, PARTICLE_GROUP):
            for tile_x in range(0, cols, PARTICLE_GROUP):
                tile_blits = []
                for y in range(tile_y, min(tile_y + PARTICLE_GROUP, rows)):
                    for x in range(tile_x, min(tile_x + PARTICLE_GROUP, cols)):
                        glyph = glyphs[y * cols + x]
                        if glyph is not None:
                            tile_blits.append((glyph, ((x - tile_x) * CELL_W, (y - tile_y) * CELL_H)))
                particle = pygame.Surface((tile_w, tile_h), pygame.SRCALPHA)
                particle.blits(tile_blits, False)
                particles.append(particle)
                particle_home.append((tile_x * CELL_W, tile_y * CELL_H))

        return particles, np.asarray(particle_home, dtype=np.float32), assembled

    def scatter():
        start = rng.uniform((0, 0), (W, H), home.shape).astype(np.float32)
        delay = rng.uniform(0, SCATTER_STAGGER, len(home))
        return start, delay, pygame.time.get_ticks()

    prepared_idx = 0
    particles, home, assembled = prepare_frame(prepared_idx)
    start, delay, t0 = scatter()
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start, delay, t0 = scatter()

        t = (pygame.time.get_ticks() - t0) / 1000
        # the video starts playing once the particles have landed
        idx = int(max(0, t - INTRO) * fps) % len(frames)
        if idx != prepared_idx:
            _, _, assembled = prepare_frame(idx, build_particles=False)
            prepared_idx = idx

        if t < INTRO:
            p = np.clip((t / INTRO - delay) / (1 - SCATTER_STAGGER), 0, 1)
            p = (p * p * (3 - 2 * p))[:, None]  # smooth ease in/out
            pos = start + (home - start) * p
            moving_blits = [(particle, pos[i]) for i, particle in enumerate(particles)]
            screen.fill(BACKGROUND)
            screen.blits(moving_blits, False)
        else:
            screen.blit(assembled, (0, 0))
        pygame.display.flip()
        clock.tick(30)


if __name__ == "__main__":
    main()
