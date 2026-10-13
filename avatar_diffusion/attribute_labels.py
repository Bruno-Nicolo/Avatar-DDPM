"""Human-readable descriptions for Cartoon Set's numeric variants.

These are approximate visual descriptions, not names supplied by Google.
Similar artwork variants share a phrase. Hair and facial-hair descriptions are based on the
training-image visual audit in experiments/results/hair-label-audit/; they are
not official metadata names. Length and texture refer to the visible hairstyle.
"""

from avatar_diffusion.data import ATTRIBUTE_VARIANTS


HAIR_GROUPS = {
    'a bald head': (0,),
    'a receding hairline': (1, 2, 108, 109, 110),
    'a close buzz cut': (18, 19, 20, 21, 22),
    'curly pigtails': (3, 29),
    'wavy pigtails': (4, 28),
    'straight pigtails': (96,),
    'a rounded afro': (5, 15),
    'a spiky afro': (8,),
    'long tight curls': (6, 13),
    'medium length curly hair': (7,),
    'short curly hair': (11, 12, 14, 16, 17, 23),
    'long wavy hair': (25, 33, 78, 85, 90, 93, 100, 101, 103),
    'short wavy hair': (31, 32, 37, 39, 43, 44, 45, 89),
    'a wavy bob': (9, 10, 24, 26, 30, 34, 36, 38, 42, 48, 91, 97),
    'a straight bob': (60, 66, 69, 71, 73, 75, 80, 81, 82, 86, 88, 98, 106),
    'hair in a high bun': (55, 68, 74, 84),
    'a high ponytail': (27, 35, 41, 56, 59, 95),
    'a side ponytail': (87, 102),
    'long straight hair': (40, 47, 57, 58, 63, 64, 65, 70, 79, 94, 107),
    'short side swept hair': (49, 50, 51, 52, 53, 54, 61, 62, 67, 72, 76, 83, 92, 99, 104, 105),
    'short spiky hair': (46, 77),
}


def _hair_labels() -> tuple[str, ...]:
    labels = [None] * ATTRIBUTE_VARIANTS["hair"]
    for phrase, indices in HAIR_GROUPS.items():
        for index in indices:
            if labels[index] is not None:
                raise ValueError(f"Hair variant {index} has more than one label")
            labels[index] = phrase
    if any(label is None for label in labels):
        raise ValueError("Some hair variants have no label")
    return tuple(labels)


ATTRIBUTE_LABELS = {
    "chin_length": ("a short chin", "a medium length chin", "a long chin"),
    "eye_angle": ("inward angled eyes", "level eyes", "outward angled eyes"),
    "eye_lashes": ("no visible eyelashes", "visible eyelashes"),
    "eye_lid": ("subtle eyelids", "defined eyelids"),
    "eyebrow_shape": (
        "softly arched eyebrows", "high arched eyebrows", "straight eyebrows",
        "rounded eyebrows", "curved eyebrows", "sparse eyebrows",
        "gently curved eyebrows", "broad arched eyebrows", "angled eyebrows",
        "short arched eyebrows", "low curved eyebrows", "flat eyebrows",
        "thick rounded eyebrows", "feathered eyebrows",
    ),
    "eyebrow_weight": ("light eyebrow strokes", "bold eyebrow strokes"),
    "eyebrow_thickness": (
        "very thin eyebrows", "thin eyebrows", "thick eyebrows", "very thick eyebrows",
    ),
    "eyebrow_width": ("narrow eyebrows", "medium width eyebrows", "wide eyebrows"),
    "eye_color": ("brown eyes", "blue eyes", "green eyes", "gray eyes", "black eyes"),
    "eye_eyebrow_distance": (
        "close eyebrow spacing", "medium eyebrow spacing", "wide eyebrow spacing",
    ),
    "eye_slant": ("upward slanting eyes", "level eye slant", "downward slanting eyes"),
    "face_color": (
        "deep brown skin", "dark brown skin", "medium brown skin", "warm brown skin",
        "golden tan skin", "light tan skin", "peach skin", "fair beige skin",
        "light beige skin", "pale peach skin", "very pale skin",
    ),
    "face_shape": (
        "a pointed face", "an oval face", "a narrow face", "a rounded oval face",
        "an angular face", "a round face", "a broad face",
    ),
    "facial_hair": (
        "a short beard", "a thin mustache", "a full beard", "a chin beard",
        "a pointed goatee", "a thick mustache", "a mustache and goatee",
        "a mustache and goatee", "a chinstrap beard", "a short beard",
        "a rounded beard", "a full beard", "a chinstrap beard",
        "a faint mustache", "no facial hair",
    ),
    "glasses": (
        "round tinted glasses", "oval sunglasses", "thin framed glasses",
        "square glasses", "oval glasses", "round wire glasses",
        "oversized glasses", "round colored glasses", "dark sunglasses",
        "colored sunglasses", "heart shaped sunglasses", "no glasses",
    ),
    "glasses_color": (
        "black glasses frames", "cream glasses frames", "navy blue glasses frames",
        "red glasses frames", "gray glasses frames", "yellow glasses frames",
        "pink glasses frames",
    ),
    "hair": _hair_labels(),
    "hair_color": (
        "pale blond hair", "golden blond hair", "copper hair", "auburn hair",
        "honey blond hair", "chestnut brown hair", "dark brown hair",
        "black hair", "slate gray hair", "silver white hair",
    ),
}

if ATTRIBUTE_LABELS.keys() != ATTRIBUTE_VARIANTS.keys() or any(
    len(ATTRIBUTE_LABELS[name]) != variants for name, variants in ATTRIBUTE_VARIANTS.items()
):
    raise ValueError("Semantic labels do not cover the Cartoon Set schema")
