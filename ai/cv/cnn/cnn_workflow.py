
# Manim CE >= 0.18 recommended
from manim import *
import numpy as np
from PIL import Image
import math
import random


IMAGE_PATH = "/Users/subbu/study/MS_AI_KSU/summer2025/CS7998-Research/datasets/mbrset-a-mobile-brazilian-retinal-dataset-1.0/1.1.jpg"  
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

def load_and_preprocess(path, size=DISPLAY_SIZE):
    img = Image.open(path).convert("L")  # grayscale
    img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr  # (H, W), float32

def conv2d_single(img, kernel, stride=1, padding=1):
    """Simple 2D conv with zero padding, for demo (single channel)."""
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
    # normalize to 0..1 for display
    out = out - out.min()
    if out.max() > 1e-8:
        out /= out.max()
    return out

def relu(x):
    return np.maximum(0, x)

def maxpool2x2(x):
    H, W = x.shape
    H2, W2 = H//2, W//2
    y = np.zeros((H2, W2), dtype=np.float32)
    for i in range(H2):
        for j in range(W2):
            patch = x[2*i:2*i+2, 2*j:2*j+2]
            y[i, j] = np.max(patch)
    return y

def to_image_mobject(array2d, show_size=SHOW_SIZE):
    """Convert a 2D array [0,1] to ImageMobject (grayscale)."""
    arr = (np.clip(array2d, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize((show_size, show_size), Image.NEAREST)
    return ImageMobject(img)

def label_box(obj, text, above=True, scale=0.5):
    t = Text(text).scale(scale)
    if above:
        t.next_to(obj, UP, buff=0.15)
    else:
        t.next_to(obj, DOWN, buff=0.15)
    return t

class CNNWorkflow(Scene):
    def construct(self):
        title = Text("CNN: From Image → Conv → ReLU → Pool → Dense → Softmax → Training", weight=BOLD).scale(0.6)
        self.play(FadeIn(title))
        self.wait(0.5)
        self.play(title.animate.to_edge(UP))

        # 1) Load & show input image and preprocessing
        try:
            img = load_and_preprocess(IMAGE_PATH)
        except Exception:
            # fallback: synthetic image if file missing
            img = self.synthetic_image()

        img_disp = to_image_mobject(img)
        img_disp.shift(LEFT*4 + DOWN*0.5)
        img_lbl = label_box(img_disp, "Preprocessed Input (grayscale)", above=True)
        self.play(FadeIn(img_disp), FadeIn(img_lbl))
        self.wait(0.4)

        # 2) Show convolution kernels and a moving window animation (subset)
        kernels = []
        k_labels = []
        x_offset = -1.2
        y_offset = 1.0
        for i, (name, k) in enumerate(KERNELS.items()):
            km = self.kernel_table(k, name)
            km.scale(0.5)
            km.to_edge(UP, buff=0.9).shift(RIGHT*(i*2.2 + 0.4))
            kernels.append(km)
            self.play(FadeIn(km))
            k_labels.append(km[0])  # caption group first element
        self.wait(0.3)

        # Take first kernel to animate sliding window & feature map creation
        kname, karr = list(KERNELS.items())[0]
        conv_out = conv2d_single(img, karr, stride=1, padding=1)
        conv_disp = to_image_mobject(conv_out)
        conv_disp.next_to(img_disp, RIGHT, buff=1.0)
        conv_lbl = label_box(conv_disp, f"Convolution with {kname}", above=True)
        self.play(FadeIn(conv_disp), FadeIn(conv_lbl))
        self.wait(0.2)

        # Draw a sliding 3x3 window rectangle over input to hint computation at a few spots
        win = Square(side_length=img_disp.get_width()/ (img.shape[1]/3)).set_stroke(YELLOW, 3).set_fill(opacity=0)
        # Compute pixel pitch (approx) for mapping window to image
        # We'll just place a few sample positions
        sample_positions = [
            (-0.9, +0.9),
            (-0.4, +0.2),
            (+0.2, -0.4),
            (+0.8, -0.8),
        ]
        for (nx, ny) in sample_positions:
            pos = img_disp.get_center() + np.array([nx*img_disp.get_width()/2, ny*img_disp.get_height()/2, 0])
            self.play(FadeIn(win.move_to(pos)), run_time=0.3)
            self.play(Indicate(win, color=YELLOW))
            self.wait(0.1)
        self.play(FadeOut(win), run_time=0.3)

        # 3) ReLU activation
        relu_out = relu(conv_out)
        relu_disp = to_image_mobject(relu_out)
        relu_disp.next_to(conv_disp, RIGHT, buff=1.0)
        relu_lbl = label_box(relu_disp, "ReLU", above=True)
        arrow1 = Arrow(conv_disp.get_right(), relu_disp.get_left(), buff=0.2)
        self.play(GrowArrow(arrow1), FadeIn(relu_disp), FadeIn(relu_lbl))
        self.wait(0.2)

        # 4) MaxPool 2x2
        pool_out = maxpool2x2(relu_out)
        pool_disp = to_image_mobject(pool_out)
        pool_disp.next_to(relu_disp, RIGHT, buff=1.0)
        pool_lbl = label_box(pool_disp, "MaxPool 2×2", above=True)
        arrow2 = Arrow(relu_disp.get_right(), pool_disp.get_left(), buff=0.2)
        self.play(GrowArrow(arrow2), FadeIn(pool_disp), FadeIn(pool_lbl))
        self.wait(0.2)

        # 5) Multi-filter feature maps (stacked)
        fmap_group = self.feature_map_grid(img, list(KERNELS.values())[:3], scale=0.42)
        fmap_group.next_to(pool_disp, RIGHT, buff=1.0).shift(UP*0.1)
        fmap_lbl = Text("Feature maps (multiple filters)", slant=ITALIC).scale(0.4).next_to(fmap_group, UP, buff=0.1)
        self.play(FadeIn(fmap_group), FadeIn(fmap_lbl))
        self.wait(0.3)

        # 6) Flatten → Dense → Softmax (class bars)
        # Fake a small class score vector for demonstration
        classes = ["cat", "dog", "car", "plane", "flower"]
        scores = np.array([0.15, 0.6, 0.08, 0.07, 0.10], dtype=float)
        dense_group, softmax_group = self.class_bars(classes, scores)
        dense_group.next_to(fmap_group, DOWN, buff=0.6).align_to(fmap_group, LEFT)
        softmax_group.next_to(dense_group, RIGHT, buff=1.0)
        self.play(FadeIn(dense_group))
        self.play(FadeIn(softmax_group))
        self.wait(0.4)

        # 7) Training animation (simulated): batches + live loss curve
        train_title = Text("Training (simulated): batches, loss decreasing", weight=BOLD).scale(0.5)
        train_title.to_edge(DOWN)
        self.play(FadeIn(train_title))

        axes = Axes(
            x_range=[0, 20, 5],
            y_range=[0, 1.0, 0.25],
            x_length=4.8, y_length=2.4,
            tips=False,
        )
        axes.to_edge(RIGHT).shift(DOWN*0.5)
        y_label = axes.get_y_axis_label(Tex("Loss"), edge=LEFT, direction=LEFT*0.2)
        x_label = axes.get_x_axis_label(Tex("Epoch"), edge=DOWN)
        self.play(Create(axes), FadeIn(y_label), FadeIn(x_label))

        # Simulated decreasing loss curve
        loss_tracker = ValueTracker(0.95)
        epoch_tracker = ValueTracker(0.0)
        loss_dots = always_redraw(lambda: Dot(
            axes.coords_to_point(epoch_tracker.get_value(), loss_tracker.get_value()),
            color=RED, radius=0.035
        ))
        loss_line = VMobject(color=RED)
        points = []

        self.play(FadeIn(loss_dots))
        last_loss = loss_tracker.get_value()
        for ep in range(1, 21):
            # expo decay + small noise
            new_loss = 0.95 * math.exp(-ep/10.0) + random.uniform(-0.02, 0.02)
            new_loss = max(0.05, min(0.95, new_loss))
            loss_tracker.set_value(new_loss)
            epoch_tracker.set_value(ep)
            points.append(axes.coords_to_point(ep, new_loss))
            loss_line.set_points_smoothly(points)
            if len(points) > 1:
                self.play(Create(loss_line), run_time=0.15)
            self.wait(0.05)

        # Mini-batch icons & "weight update" flashes
        batch_group = VGroup(*[Square(0.25, color=BLUE).set_fill(BLUE, 0.6) for _ in range(6)])
        batch_group.arrange_in_grid(rows=2, cols=3, buff=0.12)
        batch_group.next_to(axes, LEFT, buff=1.0)
        batch_lbl = Text("Mini-batch", slant=ITALIC).scale(0.4).next_to(batch_group, UP, buff=0.1)
        self.play(FadeIn(batch_group), FadeIn(batch_lbl))
        for _ in range(3):
            self.play(*[batch.animate.set_fill(YELLOW, 0.6) for batch in batch_group], run_time=0.15)
            self.play(*[batch.animate.set_fill(BLUE, 0.6) for batch in batch_group], run_time=0.15)

        # Weight update spark near feature maps
        spark = Star(n=7, outer_radius=0.25, inner_radius=0.1, color=YELLOW).set_fill(YELLOW, 0.8)
        spark.move_to(fmap_group.get_center())
        self.play(FadeIn(spark, scale=0.1))
        self.play(FadeOut(spark), run_time=0.4)

        outro = Text("Done! You can swap any image, kernels, or sizes.", weight=BOLD).scale(0.5)
        outro.next_to(train_title, UP, buff=0.2)
        self.play(FadeIn(outro))
        self.wait(1.0)

    # ---------- Utility draw helpers ----------
    def kernel_table(self, k, name):
        """Render a small 3x3 numeric kernel as a table with a caption."""
        entries = [[f"{k[i,j]:.0f}" for j in range(k.shape[1])] for i in range(k.shape[0])]
        t = Table(entries, include_outer_lines=True, element_to_mobject=Text).scale(0.5)
        caption = Text(name, slant=ITALIC).scale(0.4).next_to(t, UP, buff=0.1)
        return VGroup(caption, t)

    # def feature_map_grid(self, img, kernels, scale=0.45):
    #     """Apply several kernels → ReLU → Pool, show as a small grid of feature maps."""
    #     maps = []
    #     for k in kernels:
    #         c = conv2d_single(img, k, stride=1, padding=1)
    #         c = relu(c)
    #         c = maxpool2x2(c)
    #         maps.append(to_image_mobject(c))
    #     vg = VGroup(*maps).arrange_in_grid(rows=1, cols=len(maps), buff=0.3)
    #     vg.scale(scale)
    #     return vg

    def feature_map_grid(self, img, kernels, scale=0.45):
        """Apply several kernels → ReLU → Pool, show as a small row of feature maps."""
        maps = []
        for k in kernels:
            c = conv2d_single(img, k, stride=1, padding=1)
            c = relu(c)
            c = maxpool2x2(c)
            maps.append(to_image_mobject(c))
        # Use Group (not VGroup) because ImageMobject is not a VMobject
        g = Group(*maps)
        # If your Manim version supports arrange_in_grid on Group, keep this:
        try:
            g.arrange_in_grid(rows=1, cols=len(maps), buff=0.3)
        except Exception:
            # Fallback for older versions: arrange horizontally
            g.arrange(RIGHT, buff=0.3)
        g.scale(scale)
        return g


    def class_bars(self, classes, scores):
        """Show a Dense layer output and softmax-normalized bars."""
        scores = scores / scores.sum()
        # Dense (pre-softmax) bars (fake logits shown as bars height)
        dense_group = VGroup()
        dense_title = Text("Dense layer output (logits)", slant=ITALIC).scale(0.4)
        dense_bars = VGroup()
        for i, (c, s) in enumerate(zip(classes, scores)):
            bar = Rectangle(width=0.2, height=0.4 + 0.8*s, color=WHITE).set_fill(BLUE, 0.6)
            lab = Text(c).scale(0.35).next_to(bar, DOWN, buff=0.05)
            g = VGroup(bar, lab)
            dense_bars.add(g)
        dense_bars.arrange(RIGHT, buff=0.25)
        dense_group.add(dense_title, dense_bars)
        dense_title.next_to(dense_bars, UP, buff=0.1)

        # Softmax bars (normalized probabilities)
        sm_group = VGroup()
        sm_title = Text("Softmax (probabilities)", slant=ITALIC).scale(0.4)
        sm_bars = VGroup()
        for i, (c, s) in enumerate(zip(classes, scores)):
            bar = Rectangle(width=0.2, height=0.4 + 1.2*s, color=WHITE).set_fill(GREEN, 0.6)
            lab = Text(f"{c} {s*100:.1f}%").scale(0.33).next_to(bar, DOWN, buff=0.05)
            g = VGroup(bar, lab)
            sm_bars.add(g)
        sm_bars.arrange(RIGHT, buff=0.25)
        sm_group.add(sm_title, sm_bars)
        sm_title.next_to(sm_bars, UP, buff=0.1)

        return dense_group, sm_group

    def synthetic_image(self, size=DISPLAY_SIZE):
        """Fallback: generate a simple synthetic grayscale image with shapes."""
        arr = np.zeros((size, size), dtype=np.float32)
        # draw a circle
        cy, cx, r = size//2, size//2, size//3
        for y in range(size):
            for x in range(size):
                if (x-cx)**2 + (y-cy)**2 <= r*r:
                    arr[y, x] = 0.8
        # add a diagonal stripe
        for i in range(size):
            if 0 <= i < size and 0 <= i+3 < size:
                arr[i, i:i+3] = 1.0
        # normalize
        arr = (arr - arr.min())
        if arr.max() > 1e-8:
            arr /= arr.max()
        return arr
