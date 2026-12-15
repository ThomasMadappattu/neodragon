"""
Visual + audio styles. A style is plain data: add one here (or pass a JSON file with --style_file)
to give a new video series its own look without touching the renderers.
"""
import json

STYLES = {
    "cooking": {
        "bg": "#FAF3E6",            # cream page
        "bg2": "#F3E3C7",           # gradient bottom
        "fg": "#3C2A1E",            # main text
        "muted": "#8C6A50",
        "accent": "#E8590C",        # highlights, badges
        "caption_bg": "#2B1D14D9",  # RGBA hex, caption box
        "caption_fg": "#FFF8EE",
        "font": "sans",             # sans | serif | mono (see overlays.FONTS)
        "title_font": "serif",
        "mermaid": {
            "theme": "base",
            "themeVariables": {
                "primaryColor": "#FFE8CC", "primaryBorderColor": "#E8590C", "primaryTextColor": "#3C2A1E",
                "secondaryColor": "#FFF4E6", "tertiaryColor": "#FFF9DB", "lineColor": "#8C5A3C",
                "fontFamily": "Segoe UI, Helvetica, Arial, sans-serif", "fontSize": "20px",
                "background": "#FAF3E6"},
        },
        "hot": "stroke:#E8590C,stroke-width:4px",       # node in focus
        "dim": "opacity:0.18",                          # node not revealed yet
        "music": {"key": "F", "scale": "major_pentatonic", "tempo": 70, "brightness": 0.6, "purr": False},
        "music_volume": 0.45,
        "broll_suffix": ("cozy toon kitchen, cute 3D animated movie style, warm soft lighting, "
                         "simple background, static camera, gentle slow motion"),
    },
    "explainer": {
        "bg": "#151A23",
        "bg2": "#1D2533",
        "fg": "#E6EDF3",
        "muted": "#8B98A5",
        "accent": "#4DABF7",
        "caption_bg": "#000000B3",
        "caption_fg": "#F1F5F9",
        "font": "sans",
        "title_font": "sans",
        "mermaid": {
            "theme": "base",
            "themeVariables": {
                "primaryColor": "#1F3A5F", "primaryBorderColor": "#4DABF7", "primaryTextColor": "#E6EDF3",
                "secondaryColor": "#243B53", "tertiaryColor": "#1D2533", "lineColor": "#8B98A5",
                "textColor": "#E6EDF3", "fontFamily": "Segoe UI, Helvetica, Arial, sans-serif",
                "fontSize": "20px", "background": "#151A23"},
        },
        "hot": "stroke:#FFD43B,stroke-width:4px",
        "dim": "opacity:0.15",
        "music": {"key": "D", "scale": "dorian", "tempo": 60, "brightness": 0.4, "purr": False},
        "music_volume": 0.35,
        "broll_suffix": ("clean toon illustration style, cute 3D animated, soft lighting, simple background, "
                         "static camera, gentle slow motion"),
    },
}


def get_style(name="explainer", style_file=None):
    base = dict(STYLES.get(name) or STYLES["explainer"])
    if style_file:
        with open(style_file, encoding="utf-8") as f:
            base.update(json.load(f))
    return base


def rgba(hex_str):
    """'#RRGGBB' or '#RRGGBBAA' -> (r, g, b, a)."""
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = int(h[6:8], 16) if len(h) >= 8 else 255
    return (r, g, b, a)
