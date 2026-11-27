def _clamp(value, lower, upper):
    return max(lower, min(value, upper))


def _axis_window_4096(p1, p2, center_min, center_max, image_limit, crop_size=4096):
    """Return [start, end) crop window for one axis.

    Rules:
    - Default: keep window inside center-crop bounds and contain the patch.
    - If patch is already outside center-crop on one side, align crop on that
      outside patch edge and extend toward image center.
    """
    if image_limit < crop_size:
        raise ValueError(f"Image axis {image_limit} is smaller than crop size {crop_size}")

    # If patch is outside the center bounds on one side, anchor to its outer edge.
    if p1 < center_min and p2 <= center_max:
        start = p1
    elif p2 > center_max and p1 >= center_min:
        start = p2 - crop_size
    elif p1 < center_min and p2 > center_max:
        start = int(round((p1 + p2) / 2.0)) - crop_size // 2
    else:
        # Patch is inside center bounds: center around the patch center,
        # then clamp so patch remains fully covered and window stays in center bounds.
        patch_center = int(round((p1 + p2) / 2.0))
        preferred_start = patch_center - crop_size // 2

        low = max(center_min, p2 - crop_size)
        high = min(center_max - crop_size, p1)

        if low <= high:
            start = _clamp(preferred_start, low, high)
        else:
            start = _clamp(preferred_start, center_min, center_max - crop_size)

    # Always keep the final crop inside the image extent.
    start = _clamp(start, 0, image_limit - crop_size)
    end = start + crop_size
    return int(start), int(end)


def compute_4096_crop_box(img_shape, patch_coords, crop_size=4096):
    """Compute (x1, y1, x2, y2) for a 4096x4096 crop containing patch_coords.

    center-crop bounds:
    - landscape: 6144 x 4096
    - portrait:  4096 x 6144
    """
    h, w = img_shape[:2]

    if w >= h:
        bound_w, bound_h = 6144, 4096
    else:
        bound_w, bound_h = 4096, 6144

    bound_w = min(bound_w, w)
    bound_h = min(bound_h, h)

    center_x1 = (w - bound_w) // 2
    center_y1 = (h - bound_h) // 2
    center_x2 = center_x1 + bound_w
    center_y2 = center_y1 + bound_h

    px1 = int(round(float(patch_coords["x1"])))
    py1 = int(round(float(patch_coords["y1"])))
    px2 = int(round(float(patch_coords["x2"])))
    py2 = int(round(float(patch_coords["y2"])))

    x1, x2 = _axis_window_4096(px1, px2, center_x1, center_x2, w, crop_size=crop_size)
    y1, y2 = _axis_window_4096(py1, py2, center_y1, center_y2, h, crop_size=crop_size)

    return x1, y1, x2, y2