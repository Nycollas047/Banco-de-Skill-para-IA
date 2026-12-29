"""Capability registry: what VIA can run, what each tool needs, and which ones a request selects.

The CLI executes only what :func:`plan` selects, and loads each tool through :func:`load`, so this file
is the single list of capabilities. Adding one means adding an entry here and writing its runner.

``maturity`` is ``tested`` (has automated tests) or ``experimental``. Nothing here is validated against
independent human judgement, so no capability claims more than that.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
from dataclasses import asdict, dataclass
from typing import Any, Callable

from via.core import ValidationError

# Input kinds and how a user supplies each one.
INPUT_KINDS = {
    "image": "one or more image paths",
    "image_pair": "two or more images (the first is the reference)",
    "image_set": "images plus --multiscene-targets, --multiscene-baseline or --multiscene-history",
    "fps_csv": "--fps-csv",
    "radiograph": "--radiograph",
    "frame_dir": "--frames",
    "video": "--video",
    "sequence": "--video, or --frames with --motion",
    "audio": "--audio, or --video with --av-sync",
    "av": "--video with --audio or --av-sync",
    "replay_dir": "--replay-dir",
    "replay_plan": "--replay-render",
    "scene_file": "--scenelang",
    "scene_image": "--scenelang with the generated image",
    "reference": "--scene-draft with one image",
    "texture": "--texture with images, or --texture-request",
    "texture_image": "--texture-convert with images",
    "video_panel": "--video with --panel",
    "video_scan": "--video with --scan",
}
COST_TIERS = ("low", "medium", "high", "optional_heavy")


@dataclass(frozen=True)
class Capability:
    name: str
    category: str
    purpose: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    cost_tier: str
    runner: str  # "module:function", imported only when the capability runs
    version: str = "4.0.0"
    maturity: str = "tested"
    selectable: bool = False  # accepted by --analyzers
    default: bool = False  # part of --analyzers all
    stage: str = "standalone"  # "always", "features", "post", "batch" or "standalone"
    optional_inputs: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ("module:numpy", "module:PIL")
    execution: str = "cpu"
    memory_strategy: str = "bounded"
    assumptions: tuple[str, ...] = ()
    failure_modes: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    confidence_policy: str = "rule_based_uncalibrated"


# Order matters: per-image capabilities run in this order (photometric reads the spatial result).
CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        name="input_quality",
        category="input",
        purpose="Flag compression, upscaling and other conditions that limit what a frame can show",
        inputs=("image",),
        outputs=("input_quality",),
        cost_tier="low",
        runner="via.input_quality:assess_input",
        stage="always",
        limitations=(
            "Thresholds were set and checked on the same nine screenshots.",
            "ICC profiles are reported, not applied.",
        ),
    ),
    Capability(
        name="spatial",
        category="spatial",
        purpose="Measure where detail sits: grid density, Gini, sparse cells and Harris interest points",
        inputs=("image",),
        outputs=("grid_metrics", "interest_points"),
        cost_tier="medium",
        runner="via.pipeline.steps:run_spatial",
        selectable=True,
        default=True,
        stage="features",
        failure_modes=("Noise creates corners and blur removes them.",),
        limitations=("Detail density is not image quality.",),
    ),
    Capability(
        name="sharpness",
        category="spatial",
        purpose="Estimate blur, oversharpening halos and noise versus coherent detail",
        inputs=("image",),
        outputs=("oversharpening",),
        cost_tier="high",
        runner="via.pipeline.steps:run_sharpness",
        selectable=True,
        default=True,
        stage="features",
        failure_modes=("Pixel art, cel shading and UI edges can look like halos.",),
        limitations=(
            "Depends on analysis resolution.",
            "Blur scores from 15 to 22 are inconclusive.",
        ),
    ),
    Capability(
        name="photometric",
        category="photometric",
        purpose="Measure luminance distribution, contrast, clipping and warm/cool balance",
        inputs=("image",),
        optional_inputs=("spatial",),
        outputs=("tonal_and_light",),
        cost_tier="low",
        runner="via.pipeline.steps:run_photometric",
        selectable=True,
        default=True,
        stage="features",
        assumptions=("Luma is Rec. 709 on encoded sRGB values, not physical light.",),
        limitations=("Intentional low-key or high-key art reads as clipping.",),
    ),
    Capability(
        name="neutral_sample",
        category="photometric",
        purpose="Measure temperature and tint on a patch the user says is neutral gray",
        inputs=("image",),
        outputs=("neutral_sample",),
        cost_tier="low",
        runner="via.pipeline.steps:run_neutral_sample",
        stage="features",
        assumptions=("The chosen patch is really neutral in the scene.",),
        failure_modes=("Clipped, saturated or very dark patches give unreliable values.",),
    ),
    Capability(
        name="roi",
        category="spatial",
        purpose="Compare a region of interest with its background",
        inputs=("image",),
        outputs=("roi",),
        cost_tier="low",
        runner="via.pipeline.steps:run_roi",
        selectable=True,
        default=True,
        stage="features",
        limitations=("The automatic region is a saliency proxy, not object recognition.",),
    ),
    Capability(
        name="color",
        category="color",
        purpose="Count colors, extract the dominant palette and flag gradient banding",
        inputs=("image",),
        outputs=("color",),
        cost_tier="medium",
        runner="via.pipeline.steps:run_color",
        selectable=True,
        default=True,
        stage="post",
        failure_modes=("Video compression and dithering change color counts and banding.",),
        limitations=("A color count says nothing about shader cost.",),
    ),
    Capability(
        name="hdr",
        category="hdr",
        purpose="Verify PQ/HLG signalling, peak nits and wide gamut",
        inputs=("image",),
        outputs=("hdr",),
        cost_tier="medium",
        runner="via.pipeline.steps:run_hdr",
        selectable=True,
        stage="post",
        limitations=(
            "Untagged or 8-bit SDR input is reported as unverifiable or SDR only.",
            "Tried on frames of two HDR videos; direct HDR game captures remain untested.",
        ),
    ),
    Capability(
        name="registration",
        category="registration",
        purpose="Estimate and undo scale, rotation and translation between a candidate and the reference",
        inputs=("image_pair",),
        outputs=("registration",),
        cost_tier="medium",
        runner="via.pipeline.pairs:run_registration",
        version="4.0.0",
        stage="post",
        assumptions=("Both frames show the same scene and differ by a similarity transform.",),
        failure_modes=("Parallax, moving objects and repeating patterns can give no match or a wrong one.",),
        limitations=(
            "No perspective or lens correction.",
            "Search range: scale 0.70 to 1.40, rotation up to 30 degrees.",
            "Validated on synthetic transforms only.",
        ),
    ),
    Capability(
        name="fidelity",
        category="comparison",
        purpose="Compare candidates with a reference: MAE, PSNR, SSIM-lite, comparability and regions",
        inputs=("image_pair",),
        outputs=("pixel_diff_vs_ref", "comparability", "region_differences"),
        cost_tier="medium",
        runner="via.pipeline.steps:run_fidelity",
        version="5.0.0",
        selectable=True,
        default=True,
        stage="post",
        assumptions=("Both frames show the same scene from the same camera.",),
        failure_modes=("Large lighting or renderer changes can read as not_matched.",),
        limitations=("--auto-align corrects translation only; --register adds scale and rotation, not perspective.",),
    ),
    Capability(
        name="integrity",
        category="input",
        purpose="Look for resampling, few tonal levels, overlay text, hard aliased edges and black bars",
        inputs=("image",),
        outputs=("integrity",),
        cost_tier="low",
        runner="via.pipeline.steps:run_integrity",
        selectable=True,
        stage="post",
        failure_modes=("A 2x smooth upscale leaves no trace it can find.", "Bright scene marks can look like text."),
        limitations=("Candidates about the file's past, not proof.", "Thresholds were set in-sample."),
    ),
    Capability(
        name="structure",
        category="spatial",
        purpose="Map noise and complexity per tile and sort edges into contour, texture and isolated, with gaps",
        inputs=("image",),
        outputs=("structure",),
        cost_tier="medium",
        runner="via.pipeline.steps:run_structure",
        selectable=True,
        stage="post",
        failure_modes=("Fine texture and grain look alike.",),
        limitations=("Edge kinds are decided by shape, not meaning.",),
    ),
    Capability(
        name="tone",
        category="tone",
        purpose="Measure tonal percentiles, local contrast and clipping, and how they moved between A and B",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("tone",),
        cost_tier="low",
        runner="via.pipeline.steps:run_tone",
        version="4.0.0",
        selectable=True,
        stage="post",
        assumptions=("Pixels are encoded sRGB; values are not scene or display light.",),
        failure_modes=("HUD, captions and compression are part of the distributions.",),
        limitations=("A low-key or foggy style is not a defect.", "Validated on synthetic images only."),
    ),
    Capability(
        name="vignette",
        category="photometric",
        purpose="Compare corner brightness with centre brightness, and how that moved between A and B",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("vignette",),
        cost_tier="low",
        runner="via.pipeline.steps:run_vignette",
        selectable=True,
        stage="post",
        failure_modes=("Dark objects in the corners read as vignette; HUD in the corners changes the figure.",),
        limitations=("Meaningful mainly between two captures of the same shot.", "Validated on synthetic images only."),
    ),
    Capability(
        name="chroma",
        category="chroma",
        purpose="Measure hue, saturation, Lab statistics and palette, and the color change between A and B",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("chroma",),
        cost_tier="medium",
        runner="via.pipeline.steps:run_chroma",
        version="4.0.0",
        selectable=True,
        stage="post",
        assumptions=("Pixels are encoded sRGB; values are not scene or display light.",),
        failure_modes=("HUD, captions and compression are part of the distributions.",),
        limitations=("A color statistic says nothing about quality or shader cost.", "Validated on synthetic images only."),
    ),
    Capability(
        name="look",
        category="art_direction",
        purpose="Describe light layout, color, material contrast and masses, and split an A to B change into layers",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("look", "look_change"),
        cost_tier="low",
        runner="via.pipeline.steps:run_look",
        version="5.0.0",
        maturity="experimental",
        selectable=True,
        stage="post",
        assumptions=("For the A to B layers, both frames show the same instant from the same camera.",),
        failure_modes=(
            "The strongest contrast is often a lamp or the sky, not the character.",
            "HUD, captions and compression are part of the figures.",
        ),
        limitations=(
            "Mood is a rule-based hypothesis; the studio's intention cannot be measured.",
            "Limits come from 14 game captures read by one AI model and three real A/B pairs of one game.",
        ),
    ),
    Capability(
        name="palette",
        category="art_direction",
        purpose="Propose neighbouring hues by tone area, plus an accent, as shader values that keep brightness (--palette)",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("plan", "findings"),
        cost_tier="low",
        runner="via.pipeline.palette:run_palette",
        version="5.1.0",
        maturity="experimental",
        failure_modes=(
            "Object, light and grading colors are mixed in the pixels.",
            "A reference full of characters gives their colors, not the light of the place.",
        ),
        limitations=(
            "Tuned and checked on one shader test: six scenes and one game as reference.",
            "Studies of color and emotion used isolated colors or color names, not games.",
        ),
    ),
    Capability(
        name="edge",
        category="edge",
        purpose="Measure thin edges, their density, direction and width, and which edges changed between A and B",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("edges",),
        cost_tier="medium",
        runner="via.pipeline.steps:run_edge",
        version="4.0.0",
        selectable=True,
        stage="post",
        assumptions=("A and B are compared with the same operator, thresholds and analysis width.",),
        failure_modes=(
            "Noise, film grain, dithering and compression blocks count as edges.",
            "Sub-pixel camera motion changes thin edges beyond the matching tolerance.",
        ),
        limitations=(
            "Does not tell geometry from texture, text or lighting.",
            "Edge width is a heuristic that depends on analysis resolution.",
            "Validated on synthetic images only.",
        ),
    ),
    Capability(
        name="frequency",
        category="frequency",
        purpose="Measure how spatial detail is distributed over frequencies and compare it between A and B",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("frequency",),
        cost_tier="medium",
        runner="via.pipeline.steps:run_frequency",
        version="4.0.0",
        selectable=True,
        stage="post",
        assumptions=("Images are compared at the same analysis width.",),
        failure_modes=("Sharp borders of excluded areas and overlays add energy.",),
        limitations=(
            "High-frequency energy does not separate detail from noise, aliasing or compression.",
            "Validated on synthetic images only.",
        ),
    ),
    Capability(
        name="regions",
        category="semantic_roi",
        purpose="Measure user-annotated regions and their contrast with the surroundings",
        inputs=("image",),
        optional_inputs=("image_pair",),
        outputs=("regions",),
        cost_tier="low",
        runner="via.pipeline.steps:run_regions",
        version="4.0.0",
        stage="post",
        assumptions=("The annotation matches the object it is named after.",),
        limitations=("No object recognition or automatic segmentation.",),
    ),
    Capability(
        name="goals",
        category="semantic_roi",
        purpose="Check declared scene goals against the measured regions",
        inputs=("image",),
        outputs=("goals",),
        cost_tier="low",
        runner="via.pipeline.steps:run_goals",
        version="4.0.0",
        stage="post",
        assumptions=("Entities in the goals file match the entity or name of an annotated region.",),
        limitations=("Only numeric limits on a small set of region measurements can be checked.",),
    ),
    Capability(
        name="ssim",
        category="fidelity",
        purpose="SSIM per channel, grid cell and annotated region, and as a map",
        inputs=("image_pair",),
        outputs=("ssim",),
        cost_tier="medium",
        runner="via.pipeline.steps:run_ssim",
        version="4.0.0",
        selectable=True,
        stage="post",
        assumptions=("The two frames correspond pixel by pixel after the reported alignment.",),
        failure_modes=("A small shift that was not corrected lowers SSIM without any change of detail.",),
        limitations=("Not a perceptual quality score validated against viewers.", "Validated on synthetic images only."),
    ),
    Capability(
        name="multiscene",
        category="comparison",
        purpose="Check several scenes against target ranges and a prior report",
        inputs=("image_set",),
        outputs=("multiscene",),
        cost_tier="low",
        runner="via.analyzers.multiscene:evaluate_multiscene",
        stage="batch",
        assumptions=("The scenes and targets belong to the same art style.",),
    ),
    Capability(
        name="fps",
        category="performance",
        purpose="Summarise frametime logs: averages, low percentiles, stutters and pacing",
        inputs=("fps_csv",),
        outputs=("fps",),
        cost_tier="low",
        runner="via.analyzers.fps:analyze_fps_csv",
        limitations=("A log does not explain why frames were slow and is not visual evidence.",),
    ),
    Capability(
        name="log_video_sync",
        category="performance",
        purpose="Align a frametime log with a video from marks and check each long frame against the picture",
        inputs=("video", "fps_csv"),
        outputs=("log_sync", "correlations"),
        cost_tier="low",
        runner="via.analyzers.correlation:correlate_log_video",
        version="5.3.0",
        maturity="experimental",
        assumptions=("The person's marks name the same instant in both clocks.",),
        limitations=(
            "Tested on synthetic logs and recordings only.",
            "Happening at the same time is not cause.",
        ),
    ),
    Capability(
        name="replay_plan",
        category="replay",
        purpose="Choose the moments of a recording and draw preview images of a replay, for the person to approve",
        inputs=("video", "replay_dir"),
        outputs=("replay plan", "preview images"),
        cost_tier="medium",
        runner="via.ves.plan:build_plan",
        version="5.4.0",
        maturity="experimental",
        optional_inputs=("fps_csv",),
        requirements=("module:numpy", "module:PIL", "binary:ffmpeg", "binary:ffprobe"),
        limitations=(
            "Tested on synthetic recordings and logs only.",
            "Cuts and brightness steps are found inside the analyzed window only.",
            "HDR recordings are refused: there is no tone mapping.",
        ),
    ),
    Capability(
        name="replay_render",
        category="replay",
        purpose="Render an approved plan into a 16:9 replay with a manifest of where each frame and figure came from",
        inputs=("replay_plan",),
        outputs=("replay.mp4", "manifesto.json"),
        cost_tier="high",
        runner="via.ves.render:render",
        version="5.4.0",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL", "binary:ffmpeg", "binary:ffprobe"),
        limitations=(
            "Tested on synthetic recordings and logs only.",
            "1920x1080 only; recordings above 60 FPS are shown at 60.",
        ),
    ),
    Capability(
        name="scene_plan",
        category="generation",
        purpose="Validate a SceneLang scene and write its prompt, guide image and box request",
        inputs=("scene_file",),
        outputs=("prompt", "guide", "box_request"),
        cost_tier="low",
        runner="via.bridge.scene:run",
        version="5.5.0",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL", "module:yaml"),
        limitations=(
            "A prompt states what was asked; no generator is bound to obey it.",
        ),
    ),
    Capability(
        name="scene_check",
        category="generation",
        purpose="Check a generated picture against its SceneLang scene, per element, and write the next prompt",
        inputs=("scene_image",),
        outputs=("checks", "elements", "next_prompt"),
        cost_tier="medium",
        runner="via.bridge.scene:run",
        version="5.5.0",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL", "module:yaml", "module:scipy"),
        limitations=(
            "Positions are as good as the boxes marked by the caller; VIA does not recognise objects.",
            "Boxes are rectangles, so measures include background inside them.",
            "Needs SciPy, which SceneLang uses to measure pictures.",
        ),
    ),
    Capability(
        name="scene_draft",
        category="generation",
        purpose="Read colors and light of a reference picture as fields to paste into a SceneLang scene",
        inputs=("reference",),
        outputs=("draft_yaml",),
        cost_tier="low",
        runner="via.bridge.draft:run",
        version="5.5.0",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL", "module:yaml"),
        limitations=(
            "Mood is a hypothesis from light and color, never the intention of the author.",
        ),
    ),
    Capability(
        name="texture_check",
        category="generation",
        purpose="Ask for a repeatable surface and check seams, uneven brightness, frames and repeated spots",
        inputs=("texture",),
        outputs=("prompt", "seam", "brightness", "spots", "mosaic"),
        cost_tier="low",
        runner="via.pipeline.texture:run",
        version="5.5.0",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL", "module:yaml"),
        limitations=(
            "Thresholds were checked on synthetic surfaces only.",
            "A broken rhythm (a shorter brick) shows only in the mosaic.",
            "Checks only: material maps come from texture_convert.",
        ),
    ),
    Capability(
        name="texture_convert",
        category="generation",
        purpose="Turn a generated picture into a repeatable colour map with estimated height, normal and roughness",
        inputs=("texture_image",),
        outputs=("color", "height", "normal", "roughness", "mosaic"),
        cost_tier="low",
        runner="via.pipeline.texture:convert",
        version="5.12.1",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL"),
        limitations=(
            "Height and normal are guessed from brightness; one picture carries no depth.",
            "Roughness is a placeholder; no metalness or occlusion maps.",
            "Seam removal can double lines in regular patterns.",
        ),
    ),
    Capability(
        name="video_panel",
        category="video",
        purpose="Render side-by-side videos of the frame and one map of it, with a sheet of frames and per-frame numbers",
        inputs=("video_panel",),
        outputs=("video", "sheet", "series"),
        cost_tier="medium",
        runner="via.pipeline.video:run_panel",
        version="5.12.1",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL", "binary:ffmpeg", "binary:ffprobe"),
        limitations=(
            "Shows where a measure changes, never why or whether it is a defect.",
            "No sound; constant frame rate.",
            "Maps are computed at the analysis width.",
            "With --regions, areas stay fixed on screen: nothing is recognised or followed.",
            "A comparison pairs windows by time since their start and uses the same areas on both.",
        ),
    ),
    Capability(
        name="video_scan",
        category="video",
        purpose="Read a whole video small and list where to look: cuts, still-camera stretches, dark, frozen and flashing parts",
        inputs=("video_scan",),
        outputs=("summary", "timeline", "sheet"),
        cost_tier="medium",
        runner="via.pipeline.video:run_scan",
        version="5.12.1",
        maturity="experimental",
        requirements=("module:numpy", "module:PIL", "binary:ffmpeg", "binary:ffprobe"),
        limitations=(
            "Says where to look, never whether something is a defect.",
            "Reads at 240 px: very slow camera motion or small artifacts can pass.",
            "Same framing is a guess from edges.",
        ),
    ),
    Capability(
        name="radiograph",
        category="radiography",
        purpose="Tonal, contrast, noise and blur reference for calibrating radiograph display",
        inputs=("radiograph",),
        outputs=("radiograph",),
        cost_tier="medium",
        runner="via.analyzers.radiology:analyze_radiograph_reference",
        limitations=("Never for medical diagnosis.", "Real DICOM files remain untested."),
    ),
    Capability(
        name="temporal",
        category="temporal",
        purpose="Measure frame-to-frame change and alternating (flicker) pixels",
        inputs=("frame_dir",),
        optional_inputs=("timestamps_csv",),
        outputs=("temporal",),
        cost_tier="high",
        runner="via.analyzers.temporal:analyze_sequence",
        maturity="experimental",
        memory_strategy="streaming",
        assumptions=("Frames are consecutive and the camera is still.",),
        failure_modes=("Particles, water and blinking lights also alternate.",),
        limitations=("Ghosting and edge shimmer are not identified.",),
    ),
    Capability(
        name="media_probe",
        category="input",
        purpose="Report what a video file declares: codec, size, rate, color tags, frame intervals",
        inputs=("video",),
        outputs=("media",),
        cost_tier="low",
        runner="via.analyzers.media_probe:probe_video",
        maturity="tested",
        stage="standalone",
        requirements=("binary:ffprobe",),
        assumptions=("Container metadata is what the file declares; it is not verified against pixels.",),
        failure_modes=("Missing or wrong tags are common; unknown stays unknown.",),
        limitations=("The history of the file before this encode is not recoverable.",),
    ),
    Capability(
        name="hdr_video",
        category="hdr",
        purpose="Nits, black area and wide gamut of a PQ or HLG video, on frames spread over the whole file",
        inputs=("video",),
        outputs=("hdr",),
        cost_tier="medium",
        runner="via.analyzers.hdr_video:measure_hdr_video",
        maturity="tested",
        stage="standalone",
        memory_strategy="streaming",
        requirements=("binary:ffmpeg", "binary:ffprobe"),
        assumptions=("The curve, primaries and matrix the file declares are right.",),
        failure_modes=("A flash between two sampled frames is missed.", "Compression creates single pixels far above the real peak."),
        limitations=("Nits as encoded, not what a screen shows.", "Dolby Vision and HDR10+ metadata are noticed, not applied."),
    ),
    Capability(
        name="motion",
        category="temporal",
        purpose="Optical flow, camera motion, repeated frames, temporal outliers and luminance rhythm",
        inputs=("sequence",),
        optional_inputs=("timestamps_csv",),
        outputs=("sequence",),
        cost_tier="high",
        runner="via.pipeline.video:run_video",
        version="5.0.0",
        maturity="experimental",
        stage="standalone",
        memory_strategy="streaming",
        assumptions=("Frames are consecutive, with no cuts.",),
        failure_modes=(
            "Scene cuts, particles, grain and compression all raise the outlier figure.",
            "Reading --video also needs the ffmpeg binary.",
        ),
        limitations=("Ghosting is not detected.", "Validated on synthetic sequences only."),
    ),
    Capability(
        name="audio",
        category="audio",
        purpose="Levels, clipping, silence, loudness, spectrum, onsets and A/B comparison of audio",
        inputs=("audio",),
        outputs=("audio",),
        cost_tier="medium",
        runner="via.pipeline.audio:run_audio",
        maturity="tested",
        stage="standalone",
        memory_strategy="streaming",
        assumptions=("Full scale of the file is the reference for every level.",),
        failure_modes=("Formats other than PCM or float WAV need the ffmpeg and ffprobe binaries.",),
        limitations=("No true-peak measurement.", "Does not identify what produced a sound."),
    ),
    Capability(
        name="av_sync",
        category="audio",
        purpose="Time relation between sudden visual events and audio level onsets",
        inputs=("av",),
        outputs=("av_sync",),
        cost_tier="medium",
        runner="via.pipeline.audio:run_av",
        maturity="experimental",
        stage="standalone",
        requirements=("module:numpy", "module:PIL", "binary:ffmpeg", "binary:ffprobe"),
        assumptions=("The window holds at least three distinct visual and audio events.",),
        failure_modes=("Evenly spaced events make the offset ambiguous.",),
        limitations=("A time relation is not causality.", "Validated on synthetic material only."),
    ),
)

_BY_NAME = {cap.name: cap for cap in CAPABILITIES}


def get(name: str) -> Capability:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValidationError(
            "unknown_capability", f"Unknown capability: {name!r}. Known: {', '.join(_BY_NAME)}."
        ) from None


# Order in which --analyzers names are listed in help and error text (not the execution order).
_LISTING_ORDER = ("spatial", "photometric", "sharpness", "fidelity", "roi", "color", "hdr", "edge", "frequency", "tone", "chroma", "ssim")


def selectable_names() -> tuple[str, ...]:
    names = [c.name for c in CAPABILITIES if c.selectable]
    return tuple(sorted(names, key=lambda n: _LISTING_ORDER.index(n) if n in _LISTING_ORDER else len(_LISTING_ORDER)))


def default_names() -> tuple[str, ...]:
    return tuple(c.name for c in CAPABILITIES if c.default)


def missing_requirements(cap: Capability) -> list[str]:
    """Requirements that are not installed, without importing anything."""
    missing = []
    for requirement in cap.requirements:
        kind, _, target = requirement.partition(":")
        if kind == "module":
            found = importlib.util.find_spec(target) is not None
        elif kind == "binary":
            found = shutil.which(target) is not None
        else:
            found = False
        if not found:
            missing.append(requirement)
    return missing


def load(name: str) -> Callable[..., Any]:
    """Import and return the runner of one capability."""
    cap = get(name)
    missing = missing_requirements(cap)
    if missing:
        raise ValidationError(
            "capability_unavailable",
            f"Capability {name!r} needs {', '.join(missing)}.",
            {"capability": name, "missing": missing},
        )
    module_name, _, attribute = cap.runner.partition(":")
    return getattr(importlib.import_module(module_name), attribute)


def describe() -> list[dict[str, Any]]:
    """Every capability with its contract and whether it can run here (JSON-serialisable)."""
    rows = []
    for cap in CAPABILITIES:
        row = {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(cap).items()}
        missing = missing_requirements(cap)
        row["available"] = not missing
        row["missing_requirements"] = missing
        rows.append(row)
    return rows


@dataclass(frozen=True)
class Plan:
    """``selected`` will run, ``conditional`` may run per image, ``skipped`` will not. Each with a reason."""

    selected: dict[str, str]
    conditional: dict[str, str]
    skipped: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan(
    *,
    requested: set[str],
    all_requested: bool,
    image_count: int = 0,
    has_fps_csv: bool = False,
    has_radiograph: bool = False,
    has_frames: bool = False,
    has_scene_targets: bool = False,
    has_neutral_sample: bool = False,
    check_hdr: bool = False,
    roi_off: bool = False,
    has_register: bool = False,
    has_regions: bool = False,
    has_goals: bool = False,
    has_video: bool = False,
    has_motion: bool = False,
    has_audio: bool = False,
    has_av_sync: bool = False,
    has_sync_marks: bool = False,
    has_replay_dir: bool = False,
    has_replay_plan: bool = False,
) -> Plan:
    """Decide what runs from the inputs and options. Reads no file."""
    have = {
        "image": image_count >= 1,
        "image_pair": image_count >= 2,
        "image_set": image_count >= 1 and has_scene_targets,
        "fps_csv": has_fps_csv,
        "radiograph": has_radiograph,
        "frame_dir": has_frames,
        "video": has_video,
        "sequence": has_video or (has_frames and has_motion),
        "audio": has_audio or (has_video and has_av_sync),
        "av": has_video and (has_audio or has_av_sync),
        "replay_dir": has_replay_dir,
        "replay_plan": has_replay_plan,
        # these run alone, before image planning (see cli._scene_tool)
        "scene_file": False,
        "scene_image": False,
        "reference": False,
        "texture": False,
        "texture_image": False,
        "video_panel": False,
        "video_scan": False,
    }
    selected: dict[str, str] = {}
    conditional: dict[str, str] = {}
    skipped: dict[str, str] = {}

    for cap in CAPABILITIES:
        name = cap.name
        absent = [kind for kind in cap.inputs if not have[kind]]
        if has_video and name not in ("media_probe", "hdr_video", "motion", "audio", "av_sync", "fps", "log_video_sync", "replay_plan"):
            skipped[name] = "--video takes only a frametime log beside it"
        elif has_audio and not has_video and name != "audio":
            skipped[name] = "--audio runs alone"
        elif has_frames and has_motion and name == "temporal":
            skipped[name] = "replaced by --motion"
        elif has_frames and name == "motion" and not has_motion:
            skipped[name] = "needs --motion"
        elif has_frames and name not in ("temporal", "motion"):
            skipped[name] = "--frames runs alone"
        elif absent:
            skipped[name] = "needs " + "; ".join(INPUT_KINDS[kind] for kind in absent)
        elif name == "hdr_video" and not check_hdr:
            skipped[name] = "needs --check-hdr"
        elif name == "log_video_sync" and not has_sync_marks:
            skipped[name] = "needs --sync-mark"
        elif name == "palette":
            skipped[name] = "runs alone, with --palette"
        elif name == "neutral_sample" and not has_neutral_sample:
            skipped[name] = "needs --neutral-sample"
        elif name == "registration" and not has_register:
            skipped[name] = "needs --register"
        elif name == "regions" and not has_regions:
            skipped[name] = "needs --regions"
        elif name == "goals" and not has_goals:
            skipped[name] = "needs --goals"
        elif name == "motion" and has_video and shutil.which("ffmpeg") is None:
            skipped[name] = "unavailable, needs binary:ffmpeg"
        elif name == "roi" and roi_off:
            skipped[name] = "--roi off"
        elif name == "hdr" and (check_hdr or name in requested):
            selected[name] = "requested with --check-hdr or --analyzers hdr"
        elif name == "hdr" and all_requested:
            conditional[name] = "runs only for images above 8 bits or with HDR tags"
        elif cap.selectable and name not in requested:
            skipped[name] = "not in --analyzers"
        elif missing := missing_requirements(cap):
            skipped[name] = "unavailable, needs " + ", ".join(missing)
        else:
            if cap.stage == "always":
                reason = "always runs on images"
            elif cap.selectable:
                reason = "--analyzers all" if all_requested and cap.default else "listed in --analyzers"
            else:
                reason = "its input was provided"
            selected[name] = reason
    return Plan(selected, conditional, skipped)
