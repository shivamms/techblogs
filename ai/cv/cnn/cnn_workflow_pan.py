# cnn_conveyor.py
# Manim Community Edition >= 0.18

from manim import *
import numpy as np
from PIL import Image
import math
import random

# -------------------------
# Config
# -------------------------
IMAGE_PATH = "your_image.jpg"  # point to any png/jpg; auto-grayscale & resize
DISPLAY_SIZE = 128
SHOW_SIZE = 128
KERNELS = {
    "SobelX": np.array([[+1, 0, -1],
                        [+2, 0, -2],
                        [+1, 0, -1]], dtype=float),
    "SobelY": np.array([[+1, +2, +1],
                        [ 0,  0,  0],
                        [-1, -2, -1]], dtype=float),
    "Sharpen": np.array([[ 0, -1,  0],
                         [-1,  5, -1],
                         [ 0, -1,  0]], dtype=float),
}

# -------------------------
# NumPy helpers
# -------------------------
def load_and_preprocess(path, size=DISPLAY_SIZE):
    img = Image.open(path).convert("L")
    img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr

def conv2d_single(img, kernel, stride=1, padding=1):
    k = kernel
    kh, kw = k.shape
    H, W = img.shape
    ph, pw = padding, padding
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="constant")
    out_h = (H + 2*ph - kh)//stride + 1
    out_w = (W + 2*pw - kw)//stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = padded[i*stride:i*stride+kh, j*stride:j*stride+kw]
            out[i, j] = np.sum(patch * k)
    out -= out.min()
    if out.max() > 1e-8:
        out /= out.max()
    return out

def relu(x): return np.maximum(0, x)

def maxpool2x2(x):
    H, W = x.shape
    H2, W2 = H//2, W//2
    y = np.zeros((H2, W2), dtype=np.float32)
    for i in range(H2):
        for j in range(W2):
            y[i, j] = np.max(x[2*i:2*i+2, 2*j:2*j+2])
    return y

def to_image_mobject(array2d, show_size=SHOW_SIZE):
    arr = (np.clip(array2d, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize((show_size, show_size), Image.NEAREST)
    return ImageMobject(img)

# -------------------------
# Layout helpers
# -------------------------
def make_card(mobj, title, title_above=True, title_scale=0.42):
    label = Text(title, slant=ITALIC).scale(title_scale)
    if title_above:
        label.next_to(mobj, UP, buff=0.12)
    else:
        label.next_to(mobj, DOWN, buff=0.12)
    return Group(label, mobj)

def set_uniform_panel_height(h, *mobjs):
    for m in mobjs:
        m.set_height(h)

def kernel_table(k, name):
    entries = [[f"{k[i,j]:.0f}" for j in range(k.shape[1])] for i in range(k.shape[0])]
    t = Table(entries, include_outer_lines=True, element_to_mobject=Text).scale(0.5)
    caption = Text(name, slant=ITALIC).scale(0.38).next_to(t, UP, buff=0.06)
    g = Group(caption, t)
    return g

def feature_map_strip(img, kernels, thumb_h=1.3, buff=0.25):
    thumbs = []
    for k in kernels:
        c = maxpool2x2(relu(conv2d_single(img, k, stride=1, padding=1)))
        m = to_image_mobject(c)
        m.set_height(thumb_h)  # normalize thumbnails
        thumbs.append(m)
    g = Group(*thumbs)
    try:
        g.arrange_in_grid(rows=1, cols=len(thumbs), buff=buff, aligned_edge=DOWN)
    except Exception:
        g.arrange(RIGHT, buff=buff, aligned_edge=DOWN)
    return g

def class_bars(classes, probs):
    probs = probs / probs.sum()
    # logits (fake) bars
    dense_title = Text("Dense (logits)", slant=ITALIC).scale(0.38)
    dense_bars = Group()
    for c, p in zip(classes, probs):
        bar = Rectangle(width=0.22, height=0.4 + 0.9*p, color=WHITE).set_fill(BLUE, 0.6)
        lab = Text(c).scale(0.33).next_to(bar, DOWN, buff=0.05)
        dense_bars.add(Group(bar, lab))
    dense_bars.arrange(RIGHT, buff=0.22)
    dense_title.next_to(dense_bars, UP, buff=0.06)
    dense_group = Group(dense_title, dense_bars)

    # softmax bars
    sm_title = Text("Softmax (probabilities)", slant=ITALIC).scale(0.38)
    sm_bars = Group()
    for c, p in zip(classes, probs):
        bar = Rectangle(width=0.22, height=0.5 + 1.2*p, color=WHITE).set_fill(GREEN, 0.6)
        lab = Text(f"{c} {p*100:.1f}%").scale(0.3).next_to(bar, DOWN, buff=0.05)
        sm_bars.add(Group(bar, lab))
    sm_bars.arrange(RIGHT, buff=0.22)
    sm_title.next_to(sm_bars, UP, buff=0.06)
    softmax_group = Group(sm_title, sm_bars)

    return dense_group, softmax_group

# -------------------------
# Scene with moving camera
# -------------------------
class CNNConveyor(MovingCameraScene):
    def pan_to(self, mob, dx=0, run_time=1.2, rate_func=smooth):
        """Pan camera so target mob is near center (x-wise). Optional extra dx shift."""
        frame = self.camera_frame
        target_x = mob.get_center()[0] + dx
        cur_x = frame.get_center()[0]
        return self.play(frame.animate.shift(RIGHT * (target_x - cur_x)),
                         run_time=run_time, rate_func=rate_func)

    def construct(self):
        title = Text("CNN Workflow — Left → Right Conveyor", weight=BOLD).scale(0.6)
        self.play(FadeIn(title))
        self.play(title.animate.to_edge(UP))

        # --- Input image (with fallback)
        try:
            img = load_and_preprocess(IMAGE_PATH)
        except Exception:
            img = self.synthetic_image()

        input_im = to_image_mobject(img)

        # First conv/relu/pool (use the first kernel)
        kname, karr = list(KERNELS.items())[0]
        conv_out = conv2d_single(img, karr, stride=1, padding=1)
        relu_out = relu(conv_out)
        pool_out = maxpool2x2(relu_out)

        conv_im  = to_image_mobject(conv_out)
        relu_im  = to_image_mobject(relu_out)
        pool_im  = to_image_mobject(pool_out)

        set_uniform_panel_height(2.2, input_im, conv_im, relu_im, pool_im)

        # Cards
        card_input = make_card(input_im, "Preprocessed Input")
        card_conv  = make_card(conv_im,  f"Convolution ({kname})")
        card_relu  = make_card(relu_im,  "ReLU")
        card_pool  = make_card(pool_im,  "MaxPool 2×2")

        # Feature maps from multiple kernels
        fmap_strip = feature_map_strip(img, list(KERNELS.values())[:3], thumb_h=1.2, buff=0.2)
        fmap_card  = make_card(fmap_strip, "Feature maps (multiple filters)")

        # Dense + Softmax (class bars)
        classes = ["cat", "dog", "car", "plane", "flower"]
        probs   = np.array([0.15, 0.6, 0.08, 0.07, 0.10], dtype=float)
        dense_group, softmax_group = class_bars(classes, probs)
        dense_card   = make_card(dense_group,   "Dense layer (logits)",   title_above=False)
        softmax_card = make_card(softmax_group, "Softmax (probabilities)", title_above=False)

        # Optional: kernels table, parked out of the way
        kernels_row = Group(*[kernel_table(k, n).scale(0.46) for n, k in KERNELS.items()])
        kernels_row.arrange(RIGHT, buff=0.5)
        kernels_row.to_edge(UP, buff=0.3).to_edge(RIGHT, buff=0.3)
        self.play(FadeIn(kernels_row))

        # Build the long conveyor (one row)
        cards = [card_input, card_conv, card_relu, card_pool, fmap_card, dense_card, softmax_card]
        conveyor = Group(*cards).arrange(RIGHT, buff=1.1, aligned_edge=DOWN)
        conveyor.shift(LEFT * 5)  # start slightly off-screen for smoother entry
        conveyor.next_to(title, DOWN, buff=0.5)

        # Arrows between cards
        def connect(a, b):
            return Arrow(
                a.get_right(), b.get_left(),
                buff=0.25, stroke_width=2.5, tip_length=0.18
            )
        arrows = Group(*[connect(cards[i], cards[i+1]) for i in range(len(cards)-1)])

        # Flow "packet"
        packet = Dot(color=YELLOW).scale(0.8)

        # Reveal input and center camera
        self.play(FadeIn(conveyor, target_position=card_input.get_center(), run_time=0.6))
        self.pan_to(card_input)

        # First arrow & packet to Conv
        self.play(Create(arrows[0], rate_func=linear), FadeIn(packet.move_to(cards[0].get_right())))
        self.play(packet.animate.move_to(cards[1].get_left()), run_time=0.7, rate_func=linear)
        self.play(Indicate(card_conv, color=YELLOW))
        self.pan_to(card_conv, run_time=1.0, rate_func=linear)

        # To ReLU
        self.play(Create(arrows[1], rate_func=linear))
        self.play(packet.animate.move_to(cards[2].get_left()), run_time=0.7, rate_func=linear)
        self.play(Indicate(card_relu, color=YELLOW))
        self.pan_to(card_relu, run_time=1.0, rate_func=linear)

        # To Pool
        self.play(Create(arrows[2], rate_func=linear))
        self.play(packet.animate.move_to(cards[3].get_left()), run_time=0.7, rate_func=linear)
        self.play(Indicate(card_pool, color=YELLOW))
        self.pan_to(card_pool, run_time=1.0, rate_func=linear)

        # To Feature maps
        self.play(Create(arrows[3], rate_func=linear))
        self.play(packet.animate.move_to(cards[4].get_left()), run_time=0.7, rate_func=linear)
        self.play(Indicate(fmap_card, color=YELLOW))
        self.pan_to(fmap_card, run_time=1.0, rate_func=linear)

        # To Dense
        self.play(Create(arrows[4], rate_func=linear))
        self.play(packet.animate.move_to(cards[5].get_left()), run_time=0.7, rate_func=linear)
        self.play(Indicate(dense_card, color=YELLOW))
        self.pan_to(dense_card, run_time=1.0, rate_func=linear)

        # To Softmax
        self.play(Create(arrows[5], rate_func=linear))
        self.play(packet.animate.move_to(cards[6].get_left()), run_time=0.7, rate_func=linear)
        self.play(Indicate(softmax_card, color=YELLOW))
        self.pan_to(softmax_card, run_time=1.0, rate_func=linear)

        # Training mini-panel at the end
        train_panel = self.training_mini_panel()
        train_panel.next_to(softmax_card, RIGHT, buff=1.2).align_to(softmax_card, DOWN)
        train_arrow = Arrow(softmax_card.get_right(), train_panel.get_left(), buff=0.25, stroke_width=2.5, tip_length=0.18)
        self.play(Create(train_arrow), FadeIn(train_panel))
        self.play(packet.animate.move_to(train_panel.get_left()), run_time=0.7, rate_func=linear)
        self.pan_to(train_panel, run_time=1.0, rate_func=linear)

        outro = Text("Conveyor + Camera Pan • Swap any image/kernels", slant=ITALIC).scale(0.45)
        outro.next_to(train_panel, DOWN, buff=0.5)
        self.play(FadeIn(outro))
        self.wait(1.0)

    # -------------------------
    # Small training “mini-panel” (simulated)
    # -------------------------
    def training_mini_panel(self):
        axes = Axes(
            x_range=[0, 10, 2],
            y_range=[0, 1.0, 0.25],
            x_length=3.8, y_length=1.8, tips=False,
        )
        y_label = axes.get_y_axis_label(Tex("Loss"), edge=LEFT, direction=LEFT*0.2).scale(0.7)
        x_label = axes.get_x_axis_label(Tex("Epoch"), edge=DOWN).scale(0.7)

        grp = Group(axes, y_label, x_label)

        # quick simulated curve
        points = []
        curve = VMobject(color=RED)
        for ep in range(0, 11):
            y = 0.9 * math.exp(-ep / 6.0) + random.uniform(-0.02, 0.02)
            y = np.clip(y, 0.05, 0.95)
            points.append(axes.coords_to_point(ep, y))
        curve.set_points_smoothly(points)

        title = Text("Training (simulated)", slant=ITALIC).scale(0.38).next_to(grp, UP, buff=0.1)
        panel = Group(title, grp, curve)
        return panel

    # -------------------------
    # Synthetic fallback image
    # -------------------------
    def synthetic_image(self, size=DISPLAY_SIZE):
        arr = np.zeros((size, size), dtype=np.float32)
        cy, cx, r = size//2, size//2, size//3
        yy, xx = np.ogrid[:size, :size]
        mask = (xx-cx)**2 + (yy-cy)**2 <= r*r
        arr[mask] = 0.8
        for i in range(size):
            if i+3 < size:
                arr[i, i:i+3] = 1.0
        arr -= arr.min()
        if arr.max() > 1e-8:
            arr /= arr.max()
        return arr
