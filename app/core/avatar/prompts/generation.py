def build_seedream_avatar_prompt(halo: dict[str, str], doodle: str) -> str:
    accent = (
        f"Place one small {doodle} accent entirely behind the person."
        if doodle != "none" else "Keep the pastel circle and the surrounding background plain."
    )
    return (
        "Edit reference image 1 into a real camera photograph of the same person. Keep the original face, hair, "
        "outfit, skin tone, age, and natural skin texture. Preserve the person's actual face shape, eye size, gaze, "
        "smile, lip position, and visible teeth. Keep the lips closed if they are closed in the source. "
        "Preserve eyewear and facial hair exactly as shown. "
        "Frame the original head and shoulders in a centered square, with soft photographic lighting. "
        "Level a mild selfie tilt only when the face angle and expression can stay consistent. "
        f"Use an off-white (#FAF8F5) background with one pastel circle ({halo['hex']}). {accent} "
        "Keep the face and hair photographic throughout. Do not paint, trace, cartoonize, add line art, "
        "enlarge eyes, smooth facial texture, change the expression, or add crown icons."
    )
