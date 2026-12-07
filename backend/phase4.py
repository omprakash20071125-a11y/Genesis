"""Genesis pipeline: prompt (+ optional reference image) -> static site files.

Entry point used by main.py:  run_pipeline(prompt, reference_image_path, progress)
Returns: {files, project_name, stack, warnings}

The live preview (preview.py) bundles ONLY index.html into one iframe srcdoc, so
the planner is constrained to a single-page site (index.html + css + js).
"""

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from typing import TypedDict, List, Literal, Callable
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
import logging
import time
import base64
import os
import re
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("genesis.pipeline")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
CODING_MODEL_NAME = os.getenv("GEMINI_CODING_MODEL", MODEL_NAME)
EXTENDED_SPECS = os.getenv("GENESIS_EXTENDED_SPECS", "1").strip() != "0"


def _build_llm(model_name: str) -> ChatGoogleGenerativeAI:
    kwargs = dict(model=model_name, temperature=0.7, max_retries=8)
    if "flash" in model_name.lower():
        kwargs["thinking_budget"] = 0
    return ChatGoogleGenerativeAI(**kwargs)


model = _build_llm(MODEL_NAME)          # vision + structured specs
spec_model = _build_llm(MODEL_NAME)     # text-only structured specs
coding_model = _build_llm(CODING_MODEL_NAME)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ColorToken(BaseModel):
    name: str
    value: str
    usage: str


class TypographyToken(BaseModel):
    role: str
    font: str
    weight: str
    size: str


class DesignSystemSpec(BaseModel):
    colors: List[ColorToken]
    typography: List[TypographyToken]
    spacing_scale: List[int]
    border_radius: str
    shadows: List[str]
    icon_style: str
    animation_style: str
    grid_system: str


class RequirementSpec(BaseModel):
    project_name: str
    project_type: str
    project_summary: str
    target_users: str
    primary_goal: str
    core_features: List[str]
    optional_features: List[str]
    functional_requirements: List[str]
    non_functional_requirements: List[str]
    constraints: List[str]
    research_summary: str | None
    design_summary: str | None


class ProductSpec(BaseModel):
    product_category: str
    personality: str
    tone: str
    emotional_goal: str
    design_keywords: List[str]
    differentiation: str
    branding_summary: str


class DesignToken(BaseModel):
    name: str
    hex: str
    usage: str


class DesignDirection(BaseModel):
    subject_and_audience: str = Field(description="One sentence: what this actually is, for whom")
    signature_element: str = Field(description="The ONE memorable thing this page will be known for")
    palette: List[DesignToken] = Field(description="4-6 named colors")
    display_font: str
    body_font: str
    layout_concept: str = Field(description="One-sentence layout description, not a template name")
    copy_voice: str = Field(description="Tone/register for all written content, e.g. 'plain, active-voice, no filler'")
    avoided_cliches: str = Field(description="Explicitly name which generic AI-design patterns were rejected and why")


class SectionBBox(BaseModel):
    x: float = Field(description="Left edge, as % of image width (0-100)")
    y: float = Field(description="Top edge, as % of image height (0-100)")
    width: float = Field(description="Width, as % of image width")
    height: float = Field(description="Height, as % of image height")


class ObservedColor(BaseModel):
    hex_estimate: str = Field(description="Best-guess hex code for this color, e.g. '#1a1a2e'")
    usage: str = Field(description="Where this color is used, e.g. 'button background', 'page background', 'heading text'")


class Typography(BaseModel):
    role: str = Field(description="e.g. 'h1', 'h2', 'body', 'caption', 'button label'")
    relative_size: str = Field(description="largest | large | medium | small | smallest — relative to other text on the page")
    weight: str = Field(description="bold | semibold | regular | light")
    style_notes: str = Field(description="uppercase, italic, letter-spacing look, underline, etc. — only if visible")


class Component(BaseModel):
    component_type: str = Field(description="button | input | card | image | icon | heading | paragraph | link | badge | avatar | divider | nav_item | logo | other")
    text_content: str = Field(description="Exact visible text, character for character. Empty string if none.")
    bbox: SectionBBox = Field(description="Bounding box as % of the FULL image (not section-relative)")
    colors: List[ObservedColor] = Field(description="Colors specific to this component (background, text, border)")
    typography: Typography = Field(description="Fill only if this component contains text")
    image_description: str = Field(description="If component_type is image/icon/avatar: describe what it visually depicts. Empty otherwise.")
    notes: str = Field(description="Rounded corners, shadow, border, spacing around it — anything a developer needs to recreate it")


class PageSection(BaseModel):
    section_id: str = Field(description="Short unique id, e.g. 'nav', 'hero', 'footer'")
    section_type: str = Field(description="nav | hero | feature_grid | testimonial | pricing | footer | sidebar | form | content | other")
    bbox: SectionBBox
    layout_mode: str = Field(description="flex-row | flex-column | grid | stacked | overlay")
    column_count: int
    background: ObservedColor = Field(description="Section's background color/treatment")
    spacing_density: str = Field(description="tight | normal | spacious")
    alignment: str = Field(description="left | center | right | justified")
    components: List[Component] = Field(description="All components in this section, in reading order")


class PageSpec(BaseModel):
    overall_layout: str = Field(description="single-column | sidebar-main | dashboard-grid | landing-sections | other")
    page_background: ObservedColor
    sections: List[PageSection] = Field(description="Top-to-bottom ordered list of every section on the page")


# --- UX Spec -------------------------------------------------------------
class UserFlow(BaseModel):
    flow_name: str = Field(description="e.g. 'First-time signup', 'Checkout'")
    entry_point: str = Field(description="Where the user starts this flow")
    steps: List[str] = Field(description="Ordered, concrete steps the user takes")
    exit_point: str = Field(description="What success/completion looks like")
    failure_paths: List[str] = Field(description="What happens if something goes wrong mid-flow")


class ScreenSpec(BaseModel):
    screen_id: str = Field(description="Short unique id, e.g. 'home', 'dashboard', 'settings'")
    screen_name: str
    purpose: str = Field(description="The single job this screen does")
    key_elements: List[str] = Field(description="The must-have elements/sections on this screen")
    navigates_to: List[str] = Field(description="screen_ids this screen can navigate to")
    entry_from: List[str] = Field(description="screen_ids or events that lead here")


class UXSpec(BaseModel):
    information_architecture: str = Field(description="How screens/pages relate to each other, in prose")
    navigation_pattern: str = Field(description="e.g. 'top nav + breadcrumbs', 'bottom tab bar', 'sidebar nav'")
    screens: List[ScreenSpec]
    user_flows: List[UserFlow]
    responsive_behavior: str = Field(description="How layout/navigation adapts across breakpoints")
    accessibility_requirements: List[str] = Field(description="Concrete a11y requirements: contrast, keyboard nav, ARIA, focus order, etc.")
    empty_states: List[str] = Field(description="What each key empty/zero-data state should say and offer")
    error_handling_ux: str = Field(description="How errors are surfaced to the user across the product")


# --- Component Spec ------------------------------------------------------
class ComponentVariant(BaseModel):
    variant_name: str = Field(description="e.g. 'primary', 'secondary', 'destructive'")
    description: str
    when_to_use: str


class ComponentStateSpec(BaseModel):
    state_name: str = Field(description="e.g. 'default', 'hover', 'disabled', 'loading', 'error'")
    visual_change: str = Field(description="Concrete visual difference from default state, using design_system tokens")


class ComponentDef(BaseModel):
    component_name: str = Field(description="e.g. 'Button', 'InputField', 'Card', 'NavBar'")
    component_type: str = Field(description="atom | molecule | organism (atomic design tiering)")
    purpose: str
    props: List[str] = Field(description="Configurable inputs, e.g. 'label', 'variant', 'disabled', 'icon'")
    variants: List[ComponentVariant]
    states: List[ComponentStateSpec]
    composition_notes: str = Field(description="What smaller components this is built from, if any; spacing/sizing rules referencing design_system tokens")


class ComponentSpec(BaseModel):
    components: List[ComponentDef]
    naming_convention: str = Field(description="e.g. 'PascalCase component files, kebab-case CSS classes'")
    reuse_strategy: str = Field(description="How components should be composed/shared across screens to avoid duplication")


# --- Interaction Spec ----------------------------------------------------
class InteractionRule(BaseModel):
    trigger: str = Field(description="e.g. 'click', 'hover', 'form submit', 'scroll into view'")
    element: str = Field(description="Which component/element this applies to")
    behavior: str = Field(description="What happens, concretely")
    feedback: str = Field(description="Visual/haptic/textual feedback given to the user")
    timing: str = Field(description="Duration/easing, e.g. '150ms ease-out'")


class InteractionSpec(BaseModel):
    micro_interactions: List[InteractionRule]
    form_validation_behavior: str = Field(description="When validation runs (on blur/submit/live), how errors are shown")
    loading_states: str = Field(description="Skeletons vs spinners vs progress bars, and when each is used")
    error_states: str = Field(description="How component-level and page-level errors are visually communicated")
    transition_style: str = Field(description="Page/route transition behavior")
    gesture_support: str = Field(description="Touch gestures supported, if any (swipe, drag, pinch); 'none' if not applicable")


# --- Planning schemas ----------------------------------------------------
class fileplan(BaseModel):
    filename: str = Field(description="exact filename with extension")
    purpose: str = Field(description="one clear sentence on what this file does")
    responsibilities: List[str] = Field(
        description="Specific things this file handles and nothing else — including exact "
                    "text, colors, and layout details from design_schema/design_direction where relevant"
    )
    depends_on: List[str] = Field(
        default_factory=list,
        description="Filenames this file imports, links to, or requires (empty list if none)",
    )
    generate_order: int = Field(description="Integer starting from 1. Lower number = generate first.")
    language: str = Field(default="", description="Language this file should be written in")
    package: str = Field(default="", description="Package needed for this file, if any (empty string if none)")


class all_files(BaseModel):
    project_type: str = Field(description="e.g. 'static website', 'REST API', 'CLI tool'")
    language: str = Field(description="Primary language/stack chosen for the project")
    reasoning: str = Field(description="One or two sentences explaining why this stack was chosen")
    used_research: bool = Field(description="Whether research_report informed this plan")
    used_design_schema: bool = Field(description="Whether design_schema informed this plan")
    packages: List[str] = Field(default_factory=list, description="Packages needed for the whole project")
    files: List[fileplan]


class State(TypedDict):
    prompt: str
    reference_image_path: str
    _progress: Callable | None
    new_request: str
    overall_image_design: PageSpec | None
    design_direction: DesignDirection | None
    design_direction_summary: str
    image_description: str
    research: RequirementSpec
    product_specification: ProductSpec
    design_system: DesignSystemSpec | None
    design_system_summary: str
    ux_spec: UXSpec | None
    ux_summary: str
    component_spec: ComponentSpec | None
    component_summary: str
    interaction_spec: InteractionSpec | None
    interaction_summary: str
    research_context: str
    fileplans: all_files
    file_code: dict[str, str]
    static_check_findings: List[str]


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
DESIGN_SYSTEM_TEMPLATE = """You are the design systems lead at a studio that builds durable, reusable
visual languages — not one-off page styles. Your job is to convert a requirement spec and a product's
strategic identity into a complete set of DESIGN TOKENS: the atomic visual rules every component,
page, and future designer on this project will draw from.

You are NOT designing a page. You are NOT writing HTML or CSS. You are defining the vocabulary that
HTML/CSS will later be written in. If you find yourself describing a layout, a section, or a specific
component, stop — that belongs to a later step, not here.

---
INPUT: Requirement Specification
project_name: {project_name}
project_type: {project_type}
project_summary: {project_summary}
target_users: {target_users}
core_features: {core_features}
non_functional_requirements: {non_functional_requirements}
constraints: {constraints}

INPUT: Product Specification (strategic identity)
product_category: {product_category}
personality: {personality}
tone: {tone}
emotional_goal: {emotional_goal}
design_keywords: {design_keywords}
differentiation: {differentiation}
branding_summary: {branding_summary}
---
INSTRUCTIONS
1. COLORS
   - Derive a color system that expresses personality, tone, and emotional_goal — not a generic
     "safe" palette. design_keywords must be visibly reflected in your hue, saturation, and
     contrast choices.
   - Include at minimum: a primary brand color, a secondary/accent color, a neutral/background
     scale (at least 2 neutrals — light and dark, or a background + surface), a text color
     (and secondary text color if the product needs hierarchy), and a semantic state color
     (success, error, or warning — whichever is relevant to core_features).
   - Every color must have a clear, specific usage — not "general use." E.g. "primary CTA
     buttons and active nav state," not "accent color." Usage strings for text colors should
     literally contain the word "text", and usage strings for background colors should contain
     "background" or "surface" or "page" — this is used downstream for automated contrast checks.
   - Avoid the three most common AI-default palettes unless target_users/product_category
     explicitly calls for one: (a) cream background + terracotta/rust accent, (b) near-black +
     single neon accent, (c) generic blue-and-white SaaS palette. Justify your palette choice
     through personality/tone, don't default to convention.
   - Give every token a real, memorable name (e.g. "Ink", "Signal Coral", "Paper") not "color1."
2. TYPOGRAPHY
   - Define a role for every text purpose the product will actually need, inferred from
     core_features and project_type — at minimum: a display/heading role and a body role.
     Add more roles (caption, label, button, code/mono if relevant) only if core_features or
     project_type justify them — do not pad the list.
   - Font choices must reflect tone and copy_voice implied by personality — a playful consumer
     app and an enterprise B2B tool should never converge on the same type pairing by default.
   - Use real, specific font names (Google Fonts or system-safe stacks), never "a modern
     sans-serif." If you choose a Google Font, it MUST actually be loaded via a <link> or
     @import in the generated files downstream — this is checked automatically, so only choose
     a webfont you intend to be genuinely loaded, not just named.
   - size should be a concrete value (rem or px), not relative ("large"). weight should be a
     real numeric or named weight (e.g. "600" or "semibold"), not "bold-ish."
3. SPACING SCALE
   - Provide a single consistent numeric scale (in px) that every future component will use for
     margin/padding/gap — typically 6-9 values, often following a ratio (4px base, 8px base, or
     a modular scale). Do not provide arbitrary unrelated numbers.
   - The scale's density (tight vs. spacious) should reflect spacing implications from
     product_category and target_users (e.g. a data-dense dashboard needs a tighter base unit
     than a premium marketing site).
4. BORDER RADIUS
   - Choose ONE consistent radius value or a small system (e.g. "sm/md/lg" as one string) that
     matches personality — sharp/zero radius reads differently than heavily rounded. Do not
     default to a generic "8px" without justification from tone/personality.
5. SHADOWS
   - Define 2-4 shadow levels (e.g. subtle, medium, elevated) as real CSS-compatible shadow
     values, calibrated to match the product's emotional_goal — a "trustworthy, premium" product
     usually wants soft, low-contrast shadows; a "bold, energetic" product can support harder,
     more graphic shadows. Do not just output generic Bootstrap-style shadow values without
     reasoning about fit.
6. ICON STYLE
   - Specify a concrete icon style (e.g. "outlined, 1.5px stroke, rounded caps" or "solid/filled,
     geometric") consistent with the typography weight and border_radius decisions — icon style,
     type weight, and corner treatment should feel like they belong to the same product.
7. ANIMATION STYLE
   - Describe the motion personality in concrete terms a developer can implement — easing
     (e.g. "ease-out, 200ms"), what kind of interactions get motion (hover, page transition,
     loading states), and restraint level. Ground this in emotional_goal and non_functional_requirements
     (e.g. accessibility/performance constraints may mean motion should be minimal or
     respect prefers-reduced-motion).
8. GRID SYSTEM
   - Specify a concrete, implementable grid (e.g. "12-column, 24px gutter, 1200px max-width
     container" or "CSS Grid, 4/8/12 column responsive breakpoints at 640/1024/1440px").
     Match density/complexity to project_type (a dashboard needs a more granular grid than a
     single-page landing site).
---
CONSISTENCY RULES
- Every decision must trace back to personality, tone, emotional_goal, or design_keywords from
  the Product Specification — this is not a free-form aesthetic exercise, it's a translation of
  strategic identity into implementable tokens.
- All tokens must feel like they belong to the same product. Do not let color palette, type
  pairing, radius, shadows, icon style, and motion feel like they were chosen independently of
  each other.
- Do not include layout, page structure, component composition, or any HTML/CSS. Tokens only.
- Do not invent tokens beyond what the schema asks for.
- Ensure at least one text/background color pair achieves a WCAG AA contrast ratio of 4.5:1 or
  higher — this is verified automatically downstream, and a failing pair will be flagged as a
  defect.
---
OUTPUT FORMAT
Return ONLY a valid JSON object (no markdown fences, no commentary) matching exactly this schema:
{{
  "colors": [{{"name": string, "value": string, "usage": string}}, ...],
  "typography": [{{"role": string, "font": string, "weight": string, "size": string}}, ...],
  "spacing_scale": [int, ...],
  "border_radius": string,
  "shadows": [string, ...],
  "icon_style": string,
  "animation_style": string,
  "grid_system": string
}}
"""

UX_SPEC_TEMPLATE = """You are a senior UX architect. Your job is to convert a requirement spec and
product identity into a concrete UX SPECIFICATION: the screens, navigation, flows, and edge-case
behavior every later design/dev step will build against.

You are NOT choosing colors, fonts, or component visuals — that belongs to the design system and
component spec. You ARE deciding what screens exist, how a user moves between them, and what
happens when things go wrong or are empty.

DELIVERY CONSTRAINT: the product ships as a SINGLE-PAGE static site (one index.html). "Screens" are
therefore sections or views inside that one page, reached through in-page navigation — not separate
HTML pages. Keep the screen list proportionate to that.
---
INPUT: Requirement Specification
project_name: {project_name}
project_type: {project_type}
project_summary: {project_summary}
target_users: {target_users}
primary_goal: {primary_goal}
core_features: {core_features}
optional_features: {optional_features}
functional_requirements: {functional_requirements}
non_functional_requirements: {non_functional_requirements}

INPUT: Product Specification (strategic identity)
product_category: {product_category}
personality: {personality}
emotional_goal: {emotional_goal}
---
INSTRUCTIONS
1. SCREENS — Enumerate every screen/view this project actually needs to fulfil core_features and
   primary_goal. Do not invent screens core_features don't justify; do not omit a screen a listed
   feature clearly requires. Each screen needs a single, clear purpose.
2. NAVIGATION — Decide one concrete navigation_pattern appropriate to project_type and target_users
   (e.g. a data tool suits a persistent sidebar; a marketing site suits a simple top nav). Wire every
   screen's navigates_to/entry_from so the whole screen graph is connected and reachable.
3. USER FLOWS — Write out the 2-5 most important user_flows implied by core_features and
   primary_goal, as ordered, concrete steps (not abstractions like "user completes onboarding" —
   say what they actually see and do at each step). Include realistic failure_paths, not just the
   happy path.
4. RESPONSIVE BEHAVIOR — State concretely how navigation and layout change across breakpoints,
   grounded in non_functional_requirements if they mention device targets.
5. ACCESSIBILITY — List concrete, testable accessibility_requirements (keyboard navigability, focus
   order, color contrast minimums, ARIA roles/labels for interactive elements) relevant to
   core_features — not a generic boilerplate list.
6. EMPTY STATES — For each screen that can show zero data (e.g. no results, no items yet, first
   login), specify what it says and what action it offers, in copy that matches personality/tone.
7. ERROR HANDLING — Describe one consistent, product-wide pattern for surfacing errors (inline vs.
   toast vs. modal, etc.) rather than a different pattern per screen.
---
CONSISTENCY RULES
- Every screen and flow must trace back to core_features, functional_requirements, or primary_goal.
  Do not add screens/flows unrelated to what was actually requested.
- The screen graph (navigates_to / entry_from) must be internally consistent — every screen_id
  referenced must also exist as its own ScreenSpec entry.
- Keep scope proportional to project_type — a simple tool needs a simple screen graph; do not
  over-architect.
---
user_query (for grounding, informational only): {query}
OUTPUT FORMAT
Return ONLY a valid JSON object (no markdown fences, no commentary) matching exactly this schema:
{{
  "information_architecture": string,
  "navigation_pattern": string,
  "screens": [{{"screen_id": string, "screen_name": string, "purpose": string, "key_elements": [string, ...], "navigates_to": [string, ...], "entry_from": [string, ...]}}, ...],
  "user_flows": [{{"flow_name": string, "entry_point": string, "steps": [string, ...], "exit_point": string, "failure_paths": [string, ...]}}, ...],
  "responsive_behavior": string,
  "accessibility_requirements": [string, ...],
  "empty_states": [string, ...],
  "error_handling_ux": string
}}
"""

COMPONENT_SPEC_TEMPLATE = """You are a senior design-systems/frontend architect. Your job is to define
the REUSABLE COMPONENT LIBRARY for this product — the discrete building blocks every screen will be
assembled from — grounded in the UX spec's screens and the design system's tokens.

You are NOT laying out pages (that's the file/plan step) and NOT re-defining colors/fonts (that's
already fixed in design_system — reference it, don't reinvent it).
---
INPUT: UX Spec (screens this library must support)
screens: {screens}
key_elements_by_screen: {key_elements}

INPUT: Design System (tokens this library must use)
colors: {colors}
typography: {typography}
spacing_scale: {spacing_scale}
border_radius: {border_radius}
icon_style: {icon_style}

INPUT: Product identity
personality: {personality}
design_keywords: {design_keywords}
---
INSTRUCTIONS
1. Derive the component list DIRECTLY from key_elements_by_screen — every recurring UI element
   across screens (buttons, inputs, cards, nav items, etc.) becomes exactly one ComponentDef, reused
   everywhere it appears rather than redefined per screen.
2. For each component, list only the props it genuinely needs to support its variants/states across
   all the screens that use it.
3. variants should reflect real distinctions this product needs (e.g. "primary"/"secondary" only if
   the UX spec's flows actually call for both) — do not pad with unused variants.
4. states must cover at minimum default and disabled for interactive components, plus loading/error
   where the UX spec's error_handling_ux or forms imply it.
5. composition_notes must reference design_system's actual token names/values (spacing_scale steps,
   border_radius, colors) — every size/spacing/color decision here must be traceable to a token
   already defined, never a new arbitrary value.
6. Keep component_type as atomic-design tiering (atom/molecule/organism) so dependency order between
   components is clear (atoms have no sub-components; organisms compose molecules/atoms).
7. naming_convention and reuse_strategy must be concrete enough for a code generator to follow
   mechanically, not general engineering advice. Components are plain HTML/CSS classes (no framework).
---
CONSISTENCY RULES
- Every component must be traceable to at least one screen's key_elements.
- Do not invent visual decisions the design_system doesn't already provide — reference its tokens.
- Do not include page-specific layout/composition of multiple screens together — one component's
  definition, not how screens arrange components.
---
OUTPUT FORMAT
Return ONLY a valid JSON object (no markdown fences, no commentary) matching exactly this schema:
{{
  "components": [{{"component_name": string, "component_type": string, "purpose": string, "props": [string, ...], "variants": [{{"variant_name": string, "description": string, "when_to_use": string}}, ...], "states": [{{"state_name": string, "visual_change": string}}, ...], "composition_notes": string}}, ...],
  "naming_convention": string,
  "reuse_strategy": string
}}
"""

INTERACTION_SPEC_TEMPLATE = """You are a senior interaction designer. Your job is to define exactly how
this product BEHAVES moment-to-moment — the micro-interactions, feedback, and state transitions that
make the component library and UX flows feel alive, grounded in what's already been defined.

You are NOT redefining components or screens — you are specifying their behavior under user action.
---
INPUT: Component Spec (what exists and what states it supports)
components: {components}

INPUT: UX Spec (flows and error handling this must support)
user_flows: {user_flows}
error_handling_ux: {error_handling_ux}
empty_states: {empty_states}

INPUT: Design System (motion/animation baseline already established)
animation_style: {animation_style}

INPUT: Product identity
personality: {personality}
emotional_goal: {emotional_goal}
---
INSTRUCTIONS
1. For each interactive component (from components) that plausibly needs one, write a concrete
   InteractionRule: exact trigger, the element it applies to (by component_name), the resulting
   behavior, the feedback given to the user, and timing consistent with animation_style. Do not
   write a rule for purely static/presentational components.
2. form_validation_behavior must state precisely when validation runs and how/where errors appear,
   consistent with error_handling_ux already defined in the UX spec — do not contradict it.
3. loading_states must specify which loading pattern (skeleton/spinner/progress bar) applies to which
   kind of operation (page load vs. action vs. background fetch), matching component states already
   defined for "loading" where applicable.
4. error_states must extend error_handling_ux with the specific visual treatment at the component
   level (e.g. red border + inline message under InputField on validation failure).
5. transition_style must be consistent with animation_style's easing/duration baseline — do not
   introduce a different motion language.
6. gesture_support: only include real gestures if target usage plausibly involves touch; otherwise
   state "none" explicitly rather than inventing gestures for a desktop-only tool.
---
CONSISTENCY RULES
- Every InteractionRule's element must be a component_name that already exists in the component
  spec — do not reference undefined components.
- Timing/easing across all interactions must feel like one motion language, matching animation_style.
- Do not duplicate what error_handling_ux/empty_states already say — extend them with concrete,
  component-level detail instead.
---
OUTPUT FORMAT
Return ONLY a valid JSON object (no markdown fences, no commentary) matching exactly this schema:
{{
  "micro_interactions": [{{"trigger": string, "element": string, "behavior": string, "feedback": string, "timing": string}}, ...],
  "form_validation_behavior": string,
  "loading_states": string,
  "error_states": string,
  "transition_style": string,
  "gesture_support": string
}}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def strip_think_tags(text: str) -> str:
    """Remove reasoning blocks and markdown fences so the response is raw code."""
    if not text:
        return text
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<reasoning>.*?</reasoning>", "", cleaned, flags=re.DOTALL)
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
        cleaned = re.sub(r"```$", "", cleaned.rstrip())
    return cleaned.strip()


_EXTENSION_LANGUAGE_MAP = {
    ".html": "HTML", ".htm": "HTML", ".css": "CSS",
    ".js": "JavaScript", ".mjs": "JavaScript", ".jsx": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".py": "Python",
    ".json": "JSON", ".md": "Markdown", ".svg": "SVG", ".txt": "Text",
}


def infer_language(filename: str, fallback: str = "") -> str:
    ext = os.path.splitext(filename)[1].lower()
    return _EXTENSION_LANGUAGE_MAP.get(ext, fallback or "Text")


def invoke_structured_with_retry(chain, payload: dict, node_name: str, max_attempts: int = 3):
    """Retry a structured-output chain. Also retries when the model returns None
    (Gemini occasionally does), which would otherwise crash downstream on attribute access."""
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            result = chain.invoke(payload)
            if result is None:
                raise ValueError("model returned no structured result")
            return result
        except Exception as e:  # noqa: BLE001
            last_err = e
            err_name = type(e).__name__
            is_rate_limit = "RateLimit" in err_name or "429" in str(e) or "rate_limit" in str(e).lower() \
                or "resource_exhausted" in str(e).lower()
            logger.warning("%s_invoke_failed (attempt %d/%d, %s): %r", node_name, attempt, max_attempts, err_name, e)
            if attempt == max_attempts:
                break
            if is_rate_limit:
                time.sleep(15 * attempt)
    raise last_err


# ---------------------------------------------------------------------------
# Deterministic static analysis of generated files
# ---------------------------------------------------------------------------
_LINK_HREF_RE = re.compile(r'<link[^>]+href=["\']([^"\']+)["\']', re.IGNORECASE)
_SCRIPT_SRC_RE = re.compile(r'<script[^>]+src=["\']([^"\']+)["\']', re.IGNORECASE)
_LITERAL_BUG_PATTERNS = [
    ">undefined<", ">null<", ">NaN<",
    "${undefined}", "${null}", "${NaN}",
    "'undefined'undefined", "undefinedundefined",
]
_IMG_TAG_RE = re.compile(r'<img\b[^>]*>', re.IGNORECASE)
_ANCHOR_TAG_RE = re.compile(r'<a\b[^>]*>', re.IGNORECASE)
_HREF_VALUE_RE = re.compile(r'href\s*=\s*["\']([^"\']*)["\']', re.IGNORECASE)
_VIEWPORT_META_RE = re.compile(r'<meta[^>]+name=["\']viewport["\']', re.IGNORECASE)
_ID_ATTR_RE = re.compile(r'\bid\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)


def _is_external_ref(ref: str) -> bool:
    return ref.startswith(("http://", "https://", "//", "data:"))


def detect_common_bugs(file_code: dict[str, str]) -> List[str]:
    findings: List[str] = []
    filenames = set(file_code.keys())
    basenames = {os.path.basename(fn) for fn in filenames}
    html_files = {fn: c for fn, c in file_code.items() if fn.lower().endswith((".html", ".htm"))}
    all_ids: set[str] = set()
    for c in html_files.values():
        all_ids.update(_ID_ATTR_RE.findall(c))

    for fname, content in file_code.items():
        ext = os.path.splitext(fname)[1].lower()
        if ext in (".html", ".htm"):
            for href in _LINK_HREF_RE.findall(content):
                clean = href.split("?")[0].split("#")[0].lstrip("./")
                if clean and not _is_external_ref(href) and clean not in filenames and os.path.basename(clean) not in basenames:
                    findings.append(
                        f"{fname}: <link href=\"{href}\"> does not match any generated file — "
                        f"this stylesheet will 404 and the page will fall back to unstyled defaults."
                    )
            for src in _SCRIPT_SRC_RE.findall(content):
                clean = src.split("?")[0].split("#")[0].lstrip("./")
                if clean and not _is_external_ref(src) and clean not in filenames and os.path.basename(clean) not in basenames:
                    findings.append(
                        f"{fname}: <script src=\"{src}\"> does not match any generated file — "
                        f"this script will fail to load."
                    )

            for img_tag in _IMG_TAG_RE.findall(content):
                if "alt=" not in img_tag.lower():
                    findings.append(f"{fname}: an <img> tag is missing an alt attribute. Tag: {img_tag[:80]}")

            for a_tag in _ANCHOR_TAG_RE.findall(content):
                m = _HREF_VALUE_RE.search(a_tag)
                if not m:
                    continue
                href = m.group(1).strip()
                if href in ("", "#"):
                    findings.append(f"{fname}: an <a> tag has an empty/placeholder href (\"{href}\"). Tag: {a_tag[:80]}")
                elif href.startswith("#"):
                    if href[1:] not in all_ids:
                        findings.append(
                            f"{fname}: link to \"{href}\" has no element with id=\"{href[1:]}\" — "
                            f"the in-page link goes nowhere."
                        )
                elif not _is_external_ref(href) and not href.startswith(("mailto:", "tel:", "javascript:")):
                    path = href.split("#")[0].split("?")[0].lower()
                    if path.endswith((".html", ".htm")):
                        findings.append(
                            f"{fname}: link to local page \"{href}\" — the preview only renders index.html, "
                            f"so this link will not work. Use an in-page anchor like #section-id instead."
                        )

            if "<head" in content.lower() and not _VIEWPORT_META_RE.search(content):
                findings.append(f"{fname}: no <meta name=\"viewport\"> tag — mobile layout will not scale correctly.")

        if ext in (".html", ".htm", ".js", ".mjs", ".jsx", ".ts", ".tsx"):
            for bad in _LITERAL_BUG_PATTERNS:
                if bad in content:
                    findings.append(
                        f"{fname}: contains literal \"{bad}\" — almost certainly a data-binding mismatch "
                        f"that renders as visible broken text."
                    )
    return findings


def _hex_to_rgb(hex_value: str) -> tuple[int, int, int] | None:
    h = hex_value.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return None
    try:
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return None


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(c: int) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(hex1: str, hex2: str) -> float | None:
    rgb1, rgb2 = _hex_to_rgb(hex1), _hex_to_rgb(hex2)
    if rgb1 is None or rgb2 is None:
        return None
    l1, l2 = _relative_luminance(rgb1), _relative_luminance(rgb2)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def check_color_contrast(colors: List[ColorToken]) -> List[str]:
    """Flags a text color only if it fails WCAG AA (4.5:1) against EVERY background token.
    (Light text meant for dark sections is fine as long as some background works for it.)"""
    if not colors:
        return []
    text_colors = [c for c in colors if "text" in c.usage.lower()]
    bg_colors = [c for c in colors if any(k in c.usage.lower() for k in ("background", "surface", "page"))]
    if not text_colors or not bg_colors:
        return []
    findings: List[str] = []
    for t in text_colors:
        ratios = [r for r in (_contrast_ratio(t.value, b.value) for b in bg_colors) if r is not None]
        if ratios and max(ratios) < 4.5:
            findings.append(
                f"Low contrast: text color '{t.name}' ({t.value}) reaches at most {max(ratios):.2f}:1 "
                f"against any background token — WCAG AA requires 4.5:1 for body text."
            )
    return findings


_SYSTEM_FONT_MARKERS = {
    "arial", "helvetica", "system-ui", "sans-serif", "serif", "monospace",
    "-apple-system", "blinkmacsystemfont", "segoe ui", "ui-sans-serif", "ui-serif", "ui-monospace",
    "times new roman", "courier new", "verdana", "tahoma", "georgia", "cursive", "fantasy",
}


def _font_family_name(font: str) -> str:
    return (font or "").split(",")[0].strip().strip("'\"")


def _looks_like_system_font(font_name: str) -> bool:
    return font_name.strip().lower() in _SYSTEM_FONT_MARKERS


def check_font_loading(design_system: DesignSystemSpec | None, file_code: dict[str, str]) -> List[str]:
    if not design_system or not design_system.typography:
        return []
    combined = "\n".join(file_code.values()).lower()
    findings: List[str] = []
    seen: set[str] = set()
    for t in design_system.typography:
        primary_font = _font_family_name(t.font)
        if not primary_font or primary_font.lower() in seen or _looks_like_system_font(primary_font):
            continue
        seen.add(primary_font.lower())
        variants = {primary_font.lower(), primary_font.lower().replace(" ", "+"), primary_font.lower().replace(" ", "-")}
        if not any(v in combined for v in variants):
            findings.append(
                f"design_system typography role '{t.role}' specifies font '{primary_font}', but no "
                f"Google Fonts <link>, @import, or @font-face was found — the page will fall back to a system font."
            )
    return findings


_ROOT_VAR_RE = re.compile(r'--([\w-]+)\s*:\s*(#[0-9a-fA-F]{3,8})')
_HEX_COLOR_RE = re.compile(r'#[0-9a-fA-F]{3,8}\b')


def check_css_variable_usage(file_code: dict[str, str]) -> List[str]:
    css_like = {fn: c for fn, c in file_code.items() if fn.endswith((".css", ".html", ".htm"))}
    if not css_like:
        return []
    var_map: dict[str, str] = {}
    for content in css_like.values():
        for var_name, hex_value in _ROOT_VAR_RE.findall(content):
            var_map[hex_value.lower()] = var_name
    if not var_map:
        return []
    findings: List[str] = []
    for fname, content in css_like.items():
        counts: dict[str, int] = {}
        for match in _HEX_COLOR_RE.findall(content):
            val = match.lower()
            if val in var_map:
                counts[val] = counts.get(val, 0) + 1
        for val, count in counts.items():
            if count >= 3:
                findings.append(
                    f"{fname}: raw color {val} (design token --{var_map[val]}) is hardcoded {count} times "
                    f"instead of using var(--{var_map[val]})."
                )
    return findings


def validate_markup_and_css(file_code: dict[str, str]) -> List[str]:
    from html.parser import HTMLParser

    findings: List[str] = []
    void_tags = {"area", "base", "br", "col", "embed", "hr", "img", "input",
                 "link", "meta", "param", "source", "track", "wbr"}

    class _StructureChecker(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack: List[str] = []
            self.errors: List[str] = []

        def handle_starttag(self, tag, attrs):
            if tag not in void_tags:
                self.stack.append(tag)

        def handle_startendtag(self, tag, attrs):
            pass

        def handle_endtag(self, tag):
            if tag in void_tags:
                return
            if not self.stack:
                self.errors.append(f"stray closing tag </{tag}> with no open tag")
                return
            if self.stack[-1] == tag:
                self.stack.pop()
                return
            if tag in self.stack:
                self.errors.append(f"mismatched closing tag </{tag}> (top of stack was <{self.stack[-1]}>)")
                while self.stack and self.stack[-1] != tag:
                    self.stack.pop()
                if self.stack:
                    self.stack.pop()
            else:
                self.errors.append(f"closing tag </{tag}> has no corresponding open tag")

    for fname, content in file_code.items():
        if fname.endswith((".html", ".htm")):
            checker = _StructureChecker()
            try:
                checker.feed(content)
            except Exception as e:  # noqa: BLE001
                findings.append(f"{fname}: HTML failed to parse — {e}")
                continue
            if checker.errors:
                findings.append(f"{fname}: possible malformed HTML — " + "; ".join(checker.errors[:3]))
            if checker.stack:
                findings.append(f"{fname}: {len(checker.stack)} tag(s) left unclosed: {', '.join(checker.stack[:5])}")
        if fname.endswith(".css"):
            opens, closes = content.count("{"), content.count("}")
            if opens != closes:
                findings.append(f"{fname}: unbalanced CSS braces ({opens} '{{' vs {closes} '}}').")
    return findings


def static_analyzer(state: State) -> State:
    file_code = state.get('file_code', {})
    design_system = state.get('design_system')

    findings = detect_common_bugs(file_code)
    if design_system:
        findings += check_color_contrast(design_system.colors)
        findings += check_font_loading(design_system, file_code)
    findings += check_css_variable_usage(file_code)
    findings += validate_markup_and_css(file_code)

    if findings:
        logger.info("static_analyzer_found %d issue(s)", len(findings))
        for f in findings:
            logger.info("  - %s", f)
    else:
        logger.info("static_analyzer_clean")
    return {'static_check_findings': findings}


# ---------------------------------------------------------------------------
# Nodes: reference image
# ---------------------------------------------------------------------------
def get_image_schema(state: State) -> State:
    path = state.get('reference_image_path', '')
    if not path or not os.path.exists(path):
        return {'overall_image_design': None}
    try:
        with open(path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = os.path.splitext(path)[1].lower()
        mime = {".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")
        message = HumanMessage(content=[
            {"type": "text", "text": "Give me the complete detail of this image — every section, component, text, color, and layout detail, following the schema."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}}
        ])
        structured_model = model.with_structured_output(PageSpec)
        result = invoke_structured_with_retry(structured_model, [message], 'get_image_schema')
        logger.info('schema_fetched')
        return {'overall_image_design': result}
    except Exception as e:  # noqa: BLE001
        # A failed reference-image read should degrade the build, not kill it.
        logger.warning("get_image_schema_failed_continuing_without_image: %r", e)
        return {'overall_image_design': None}


def format_design_schema(state: State) -> State:
    schema = state.get('overall_image_design')
    if not schema:
        return {'image_description': "No reference image was provided."}
    lines = [
        f"Overall layout: {schema.overall_layout}",
        f"Page background: {schema.page_background.hex_estimate} ({schema.page_background.usage})",
        ""
    ]
    for section in schema.sections:
        lines.append(f"SECTION [{section.section_id}] - type: {section.section_type}")
        lines.append(f"  Position: x={section.bbox.x}%, y={section.bbox.y}%, w={section.bbox.width}%, h={section.bbox.height}%")
        lines.append(f"  Layout: {section.layout_mode}, columns: {section.column_count}, alignment: {section.alignment}, spacing: {section.spacing_density}")
        lines.append(f"  Background: {section.background.hex_estimate} ({section.background.usage})")
        for comp in section.components:
            lines.append(f"  - COMPONENT [{comp.component_type}] text: \"{comp.text_content}\"")
            lines.append(f"    Position: x={comp.bbox.x}%, y={comp.bbox.y}%, w={comp.bbox.width}%, h={comp.bbox.height}%")
            for c in comp.colors:
                lines.append(f"    Color: {c.hex_estimate} ({c.usage})")
            if comp.text_content:
                t = comp.typography
                lines.append(f"    Typography: {t.role}, size={t.relative_size}, weight={t.weight}, notes={t.style_notes}")
            if comp.image_description:
                lines.append(f"    Image depicts: {comp.image_description}")
            if comp.notes:
                lines.append(f"    Notes: {comp.notes}")
        lines.append("")
    return {'image_description': "\n".join(lines)}


# ---------------------------------------------------------------------------
# Nodes: specs
# ---------------------------------------------------------------------------
def requirements(state: State) -> State:
    prompt = PromptTemplate(
        template="""You are a requirements analyst AI. Your job is to read a user's product/project query 
(and optionally some supporting research notes and/or an image summary) and produce a 
complete, well-structured requirement specification as a single JSON object.
## Inputs
**User Query (required):**
{query}
**Research Summary (optional — may be empty):**
{research_summary}
**Image Summary (optional — may be empty):**
{image_summary}
## Instructions
1. Read the user query carefully to understand what they want to build.
2. If a research summary is provided, use it to inform feasibility, feature scope, 
   competitive context, and technical constraints. Fold its key implications into 
   the relevant fields (do not just repeat it verbatim).
3. If an image summary is provided (e.g. a description of a sketch, mockup, or 
   reference screenshot), treat it as a strong signal for UI/UX expectations, 
   layout, and feature hints. Reflect this in core_features and functional_requirements.
4. If research_summary or image_summary are missing/empty, proceed using only the 
   query — do not invent fake research or image content, and set those output 
   fields to null.
5. Infer reasonable details when the query is underspecified, but stay grounded 
   in what was actually said — do not hallucinate unrelated features.
6. Be specific and actionable. Avoid vague filler like "should be user-friendly" 
   without elaborating what that means concretely.
7. The deliverable is a static, single-page website (HTML/CSS/JavaScript, no backend). Express
   features as things that can work entirely in the browser.
## Output Format
Return ONLY a valid JSON object (no markdown fences, no commentary) matching 
exactly this schema:
{{
  "project_name": string,
  "project_type": string,
  "project_summary": string,
  "target_users": string,
  "primary_goal": string,
  "core_features": [string, ...],
  "optional_features": [string, ...],
  "functional_requirements": [string, ...],
  "non_functional_requirements": [string, ...],
  "constraints": [string, ...],
  "research_summary": string or null,
  "design_summary": string or null
}}
## Rules
- Every string field must be non-empty except research_summary and design_summary, 
  which are null when no corresponding input was provided.
- Every list must contain at least 2 items when the query gives enough information; 
  otherwise return your best reasonable inference — never an empty list unless truly 
  nothing applies.
- Do not include any text outside the JSON object.""",
        input_variables=['query', 'image_summary', 'research_summary']
    )
    chain = prompt | spec_model.with_structured_output(RequirementSpec)
    response = invoke_structured_with_retry(chain, {
        'query': state['new_request'],
        'image_summary': state['image_description'],
        'research_summary': state.get('research_context', '')
    }, 'requirements')
    logger.info('requirements_generated')
    return {'research': response}


def product_spec(state: State) -> State:
    req = state.get('research')
    prompt = PromptTemplate(
        template="""You are a Product Strategist AI. Your job is to take a technical requirement 
specification and give the product an IDENTITY — deciding what it should feel 
like, who it's really for, and how it should be perceived, above and beyond its 
literal feature list.
Your job is NOT to describe what the product does (that's already been captured). 
Your job is to decide what kind of product this is in the market, and what 
emotional/aesthetic identity will make it land.
Examples of the transformation you must perform:
- "Expense Tracker" → "Premium Finance Product"
- "Portfolio" → "Creative AI Engineer Brand"
- "CRM" → "Enterprise SaaS"
## Input: Requirement Specification
Project Name: {project_name}
Project Type: {project_type}
Project Summary: {project_summary}
Target Users: {target_users}
Primary Goal: {primary_goal}
Core Features: {core_features}
Optional Features: {optional_features}
Functional Requirements: {functional_requirements}
Non-Functional Requirements: {non_functional_requirements}
Constraints: {constraints}
Research Summary: {research_summary}
Design Summary: {design_summary}
## Instructions
1. Read between the lines of the requirement spec. Two projects with identical 
   features can have completely different identities depending on who they're 
   for and what feeling they need to evoke — decide which one this is.
2. Elevate the framing. Do not just restate project_type — reposition it into 
   a market category that signals ambition and positioning (e.g. a scheduling 
   tool for therapists might become a "Boutique Wellness Practice Platform," 
   not just "Booking App").
3. If research_summary or design_summary are provided (they may be null/empty), 
   use them to sharpen tone and differentiation — e.g. competitor positioning 
   from research, or visual cues from design notes. If they are null, rely 
   solely on the requirement spec and make well-reasoned inferences.
4. Ensure personality, tone, and emotional_goal are distinct from one another:
   - personality = the character/persona the product has, as if it were a person
   - tone = how it communicates (voice, language, visual register)
   - emotional_goal = the specific feeling the user should walk away with
5. design_keywords should be concrete, usable directly by a designer — adjectives 
   and stylistic descriptors, not vague abstractions.
6. differentiation should state what makes this product distinct from generic/
   competing alternatives in its category — grounded in the actual requirements, 
   not invented hype.
7. branding_summary should synthesize everything above into a short, cohesive 
   paragraph a designer or brand strategist could act on immediately.
## Output Format
Return ONLY a valid JSON object (no markdown fences, no commentary) matching 
exactly this schema:
{{
  "product_category": string,
  "personality": string,
  "tone": string,
  "emotional_goal": string,
  "design_keywords": [string, ...],
  "differentiation": string,
  "branding_summary": string
}}
## Rules
- Every field must be non-empty.
- design_keywords must contain 3-6 concrete, specific words (not phrases), e.g. 
  ["Professional", "Premium", "Minimal", "Confident", "Reliable"].
- Do not include any text outside the JSON object.
- Do not simply restate the project_type or project_summary — every field must 
  add strategic/emotional value beyond what the requirement spec already states.""",
        input_variables=['project_name', 'project_type', 'project_summary', 'target_users', 'primary_goal',
                         'core_features', 'optional_features', 'functional_requirements',
                         'non_functional_requirements', 'constraints', 'research_summary', 'design_summary']
    )
    chain = prompt | spec_model.with_structured_output(ProductSpec)
    response = invoke_structured_with_retry(chain, {
        'project_name': req.project_name,
        'project_type': req.project_type,
        'project_summary': req.project_summary,
        'target_users': req.target_users,
        'primary_goal': req.primary_goal,
        'core_features': req.core_features,
        'optional_features': req.optional_features,
        'functional_requirements': req.functional_requirements,
        'non_functional_requirements': req.non_functional_requirements,
        'constraints': req.constraints,
        'research_summary': req.research_summary,
        'design_summary': req.design_summary,
    }, 'product_spec')
    logger.info('product_spec_generated')
    return {'product_specification': response}


def design_system_node(state: State) -> State:
    req = state.get('research')
    product = state.get('product_specification')
    prompt = PromptTemplate(template=DESIGN_SYSTEM_TEMPLATE, input_variables=[
        'project_name', 'project_type', 'project_summary', 'target_users', 'core_features',
        'non_functional_requirements', 'constraints', 'product_category', 'personality',
        'tone', 'emotional_goal', 'design_keywords', 'differentiation', 'branding_summary'
    ])
    chain = prompt | spec_model.with_structured_output(DesignSystemSpec)
    response = invoke_structured_with_retry(chain, {
        'project_name': req.project_name,
        'project_type': req.project_type,
        'project_summary': req.project_summary,
        'target_users': req.target_users,
        'core_features': req.core_features,
        'non_functional_requirements': req.non_functional_requirements,
        'constraints': req.constraints,
        'product_category': product.product_category,
        'personality': product.personality,
        'tone': product.tone,
        'emotional_goal': product.emotional_goal,
        'design_keywords': product.design_keywords,
        'differentiation': product.differentiation,
        'branding_summary': product.branding_summary,
    }, 'design_system')
    logger.info('design_system_generated')
    return {'design_system': response}


def format_design_system(state: State) -> State:
    ds = state.get('design_system')
    if not ds:
        return {'design_system_summary': "No design system was generated."}
    colors = "\n".join(f"  - {c.name}: {c.value} ({c.usage})" for c in ds.colors)
    typography = "\n".join(f"  - {t.role}: {t.font}, weight={t.weight}, size={t.size}" for t in ds.typography)
    shadows = "\n".join(f"  - {s}" for s in ds.shadows)
    summary = f"""Colors:
{colors}
Typography:
{typography}
Spacing scale: {ds.spacing_scale}
Border radius: {ds.border_radius}
Shadows:
{shadows}
Icon style: {ds.icon_style}
Animation style: {ds.animation_style}
Grid system: {ds.grid_system}"""
    return {'design_system_summary': summary}


def ux_spec_node(state: State) -> State:
    req = state.get('research')
    product = state.get('product_specification')
    prompt = PromptTemplate(template=UX_SPEC_TEMPLATE, input_variables=[
        'project_name', 'project_type', 'project_summary', 'target_users', 'primary_goal',
        'core_features', 'optional_features', 'functional_requirements', 'non_functional_requirements',
        'product_category', 'personality', 'emotional_goal', 'query'
    ])
    chain = prompt | spec_model.with_structured_output(UXSpec)
    response = invoke_structured_with_retry(chain, {
        'project_name': req.project_name,
        'project_type': req.project_type,
        'project_summary': req.project_summary,
        'target_users': req.target_users,
        'primary_goal': req.primary_goal,
        'core_features': req.core_features,
        'optional_features': req.optional_features,
        'functional_requirements': req.functional_requirements,
        'non_functional_requirements': req.non_functional_requirements,
        'product_category': product.product_category,
        'personality': product.personality,
        'emotional_goal': product.emotional_goal,
        'query': state['new_request'],
    }, 'ux_spec')
    logger.info('ux_generated')
    return {'ux_spec': response}


def format_ux_spec(state: State) -> State:
    ux = state.get('ux_spec')
    if not ux:
        return {'ux_summary': "No UX spec was generated."}
    screens = "\n".join(
        f"  - [{s.screen_id}] {s.screen_name}: {s.purpose}\n"
        f"    key_elements: {s.key_elements}\n"
        f"    navigates_to: {s.navigates_to} | entry_from: {s.entry_from}"
        for s in ux.screens
    )
    flows = "\n".join(
        f"  - {f.flow_name}: entry={f.entry_point} -> steps={f.steps} -> exit={f.exit_point}\n"
        f"    failure_paths: {f.failure_paths}"
        for f in ux.user_flows
    )
    summary = f"""Information architecture: {ux.information_architecture}
Navigation pattern: {ux.navigation_pattern}
Screens:
{screens}
User flows:
{flows}
Responsive behavior: {ux.responsive_behavior}
Accessibility requirements: {ux.accessibility_requirements}
Empty states: {ux.empty_states}
Error handling UX: {ux.error_handling_ux}"""
    return {'ux_summary': summary}


def component_spec_node(state: State) -> State:
    ux = state.get('ux_spec')
    ds = state.get('design_system')
    product = state.get('product_specification')
    screens = [s.screen_name for s in ux.screens] if ux else []
    key_elements = {s.screen_name: s.key_elements for s in ux.screens} if ux else {}
    colors = [f"{c.name}:{c.value}" for c in ds.colors] if ds else []
    typography = [f"{t.role}:{t.font}/{t.weight}/{t.size}" for t in ds.typography] if ds else []
    prompt = PromptTemplate(template=COMPONENT_SPEC_TEMPLATE, input_variables=[
        'screens', 'key_elements', 'colors', 'typography', 'spacing_scale', 'border_radius',
        'icon_style', 'personality', 'design_keywords'
    ])
    chain = prompt | model.with_structured_output(ComponentSpec)
    response = invoke_structured_with_retry(chain, {
        'screens': screens,
        'key_elements': key_elements,
        'colors': colors,
        'typography': typography,
        'spacing_scale': ds.spacing_scale if ds else [],
        'border_radius': ds.border_radius if ds else "",
        'icon_style': ds.icon_style if ds else "",
        'personality': product.personality if product else "",
        'design_keywords': product.design_keywords if product else [],
    }, 'component_spec')
    logger.info('component_spec_generated')
    return {'component_spec': response}


def format_component_spec(state: State) -> State:
    cs = state.get('component_spec')
    if not cs:
        return {'component_summary': "No component spec was generated."}
    components = "\n".join(
        f"  - {c.component_name} ({c.component_type}): {c.purpose}\n"
        f"    props: {c.props}\n"
        f"    variants: {[(v.variant_name, v.when_to_use) for v in c.variants]}\n"
        f"    states: {[(s.state_name, s.visual_change) for s in c.states]}\n"
        f"    composition_notes: {c.composition_notes}"
        for c in cs.components
    )
    summary = f"""Naming convention: {cs.naming_convention}
Reuse strategy: {cs.reuse_strategy}
Components:
{components}"""
    return {'component_summary': summary}


def interaction_spec_node(state: State) -> State:
    cs = state.get('component_spec')
    ux = state.get('ux_spec')
    ds = state.get('design_system')
    product = state.get('product_specification')
    components = [c.component_name for c in cs.components] if cs else []
    user_flows = [f.flow_name for f in ux.user_flows] if ux else []
    prompt = PromptTemplate(template=INTERACTION_SPEC_TEMPLATE, input_variables=[
        'components', 'user_flows', 'error_handling_ux', 'empty_states', 'animation_style',
        'personality', 'emotional_goal'
    ])
    chain = prompt | spec_model.with_structured_output(InteractionSpec)
    response = invoke_structured_with_retry(chain, {
        'components': components,
        'user_flows': user_flows,
        'error_handling_ux': ux.error_handling_ux if ux else "",
        'empty_states': ux.empty_states if ux else [],
        'animation_style': ds.animation_style if ds else "",
        'personality': product.personality if product else "",
        'emotional_goal': product.emotional_goal if product else "",
    }, 'interaction_spec')
    logger.info('interaction_spec_generated')
    return {'interaction_spec': response}


def format_interaction_spec(state: State) -> State:
    ins = state.get('interaction_spec')
    if not ins:
        return {'interaction_summary': "No interaction spec was generated."}
    rules = "\n".join(
        f"  - trigger={r.trigger} on {r.element} -> {r.behavior} (feedback: {r.feedback}, timing: {r.timing})"
        for r in ins.micro_interactions
    )
    summary = f"""Micro-interactions:
{rules}
Form validation behavior: {ins.form_validation_behavior}
Loading states: {ins.loading_states}
Error states: {ins.error_states}
Transition style: {ins.transition_style}
Gesture support: {ins.gesture_support}"""
    return {'interaction_summary': summary}


def design_direction_node(state: State) -> State:
    prompt = PromptTemplate(
        template="""You are the design lead at a studio known for giving every client a
distinct visual identity. This client has rejected templated-feeling proposals before.
Ground your choices in the subject itself — its real content, audience, and the page's
single job. Do NOT default to: (1) warm cream background + serif + terracotta accent,
(2) near-black + single neon accent, (3) broadsheet/newspaper hairline-rule layout.
These are the three most common AI-generated design clusters — only use one if the
brief explicitly asks for it.
Pick a signature element: the one thing this page will be remembered by. Keep
everything else disciplined and quiet around it.
Write copy suggestions in active voice, specific to what people actually do here —
never generic marketing filler.
user_query: {query}
research_report: {research_context}
design_schema (if a reference image was provided — treat as ground truth for anything it covers): {image_description}
design_system (established tokens — stay within this palette/type, do not invent a new one): {design_system_summary}
""",
        input_variables=['query', 'research_context', 'image_description', 'design_system_summary']
    )
    chain = prompt | spec_model.with_structured_output(DesignDirection)
    response = invoke_structured_with_retry(chain, {
        'query': state['new_request'],
        'research_context': state.get('research_context', ''),
        'image_description': state['image_description'],
        'design_system_summary': state.get('design_system_summary', ''),
    }, 'design_direction')
    logger.info('design_direction_generated')
    return {'design_direction': response}


def format_design_direction(state: State) -> State:
    dd = state.get('design_direction')
    if not dd:
        return {'design_direction_summary': "No design direction was generated."}
    palette = "\n".join(f"  - {t.name}: {t.hex} ({t.usage})" for t in dd.palette)
    summary = f"""Subject/audience: {dd.subject_and_audience}
Signature element: {dd.signature_element}
Palette:
{palette}
Display font: {dd.display_font}
Body font: {dd.body_font}
Layout concept: {dd.layout_concept}
Copy voice: {dd.copy_voice}
Avoided clichés: {dd.avoided_cliches}"""
    return {'design_direction_summary': summary}


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
def planner(state: State) -> State:
    prompt = PromptTemplate(
        template="""You are an expert software architect and project planner for an AI code generation system.
Your ONLY job is to analyze the user's request together with everything already established about
this project — requirements, product identity, design system tokens, UX spec, component spec,
interaction spec, an optional research report, an optional reference-image schema, and an optional
design direction — and produce a detailed, structured project plan. You do NOT write any code. You
only plan.
---
INPUTS YOU WILL RECEIVE:
1. user_query: the user's project request.
2. research_report: findings about an external site/product referenced by the user. May be empty.
3. design_schema: exact structural extraction from a reference IMAGE (sections, components, exact
   text, colors, positions). May say "No reference image was provided" — then ignore it.
4. design_direction_summary: the project's creative signature — palette, type pairing, layout
   concept, signature element, copy voice.
5. design_system_summary: the project's TOKEN system — exact color values, typography roles,
   spacing scale, border radius, shadows, icon style, animation style, grid system. This is the
   literal implementation vocabulary every visual file must use.
6. ux_summary: the screens that must exist, navigation between them, user flows, responsive
   behavior, accessibility requirements, empty states, and error-handling pattern.
7. component_summary: the reusable component library (name, props, variants, states, composition)
   that screens must be assembled from. May be empty — then use sensible conventional components.
8. interaction_summary: exact micro-interaction behavior, form validation timing, loading/error
   states, and transition style. May be empty — then use sensible conventional behavior.
---
HOW TO USE EACH INPUT:
- design_schema (when present) is the SOURCE OF TRUTH for exact visual STRUCTURE from a reference
  image — sections, components, exact text, positions. Every section_id/component it lists MUST
  become explicit, concrete responsibilities in your file plan.
- design_system_summary is the SOURCE OF TRUTH for concrete token VALUES (hex codes, font names,
  spacing numbers, radius, shadows). Any file plan responsibility mentioning a color, font, spacing,
  or radius must reference these exact values/names — never invent new ones.
- design_direction_summary is the SOURCE OF TRUTH for the creative signature layered on top of the
  tokens (which token combination to foreground, the one memorable signature_element, copy_voice).
  It must stay consistent with design_system_summary's literal values.
- ux_summary defines which screens/views must exist and how they connect. Each screen becomes a
  <section id="..."> (or a view toggled by app.js) INSIDE index.html, wired together with in-page
  anchors exactly as navigates_to/entry_from describe. Accessibility and empty-state requirements
  must become explicit responsibilities wherever relevant.
- component_summary defines what should be built ONCE and reused — plan clearly scoped CSS classes
  (and JS helpers where needed) per reusable component so screens reuse them instead of
  re-implementing them.
- interaction_summary defines the exact runtime behavior (validation timing, loading/error
  treatment, transitions) that the JavaScript file must implement — translate each relevant
  micro_interaction into an explicit responsibility line.
- research_report only fills in behavioral/functional details none of the above cover. If it
  conflicts with design_schema/design_system_summary/ux_summary on anything structural or visual,
  those win.
---
PRECEDENCE RULE (when inputs conflict):
user_query (explicit user instructions) > design_schema (visual ground truth for structure) >
design_system_summary (token ground truth) > ux_summary (screen/flow ground truth) >
design_direction_summary (creative layer on tokens) > component_summary / interaction_summary
(behavioral detail) > research_report (general reference material).
If user_query explicitly contradicts any of the above (e.g. asks for a dark theme when tokens are
light), follow user_query and note the deviation in that section's responsibilities, but keep
everything else consistent with what wasn't contradicted.
---
PRODUCT CONSTRAINTS (these override every rule below):
- This product renders the generated project live in a browser iframe with no build step. Always
  plan a STATIC WEBSITE using ONLY HTML, CSS and JavaScript (separate files). Never plan Python,
  Node, package.json, a server, or any build tooling.
- The live preview bundles ONLY index.html (inlining its local CSS/JS). Any other .html file is never
  shown, and any link to another .html file is a dead link. Therefore plan exactly ONE HTML file,
  named index.html, that contains every screen from ux_summary as a <section id="..."> or a view
  toggled by JavaScript. All navigation links must be in-page anchors (href="#section-id") whose
  target ids exist in index.html, or JS-driven view switches.
- Plan one stylesheet (styles.css) and one script (app.js) unless the project clearly needs more.
  Use flat filenames at the project root (no subfolders).
RULES:
1. Never generate code. Only plan.
2. Be specific about each file's responsibility. Vague descriptions cause bad code.
3. Every file must have a clear, single responsibility. Do not let logic bleed between files.
4. Always specify the exact filename with correct extension.
5. Order files by dependency — files that others import or link to must come first (lower generate_order).
   Typical order: styles.css (tokens + components) = 1, app.js = 2, index.html = 3.
6. Do not over-engineer simple requests, and do not under-build real requests: index.html must contain
   one section/view per screen in ux_summary, built from the shared component classes.
7. Specify which files link to or import each other explicitly using exact filenames in depends_on.
8. Keep packages empty — a static site needs none.
9. If design_schema, ux_summary, or component_summary describe structural elements, reflect that
   structure explicitly in the relevant file's responsibilities — don't flatten it into a vague
   "build the homepage" instruction.
10. Every HTML file's <link>/<script> references MUST exactly match a filename this plan actually
    produces elsewhere in `files`. This is checked mechanically after generation.
11. Every file entry MUST include its `language` field explicitly (e.g. "HTML", "CSS", "JavaScript").
12. Element IDs/classes that app.js uses must be named in BOTH index.html's and app.js's
    responsibilities so the generator keeps them in sync.
---
IMPORTANT BEHAVIOURS:
- The plan you produce is the only instruction the code generator will receive per file. It never
  sees research_report, design_schema, design_system_summary, ux_summary, component_summary, or
  interaction_summary directly — if a detail matters, it must appear in your responsibilities text.
- Never let research_report, design_schema, design_system_summary, ux_summary, component_summary,
  or interaction_summary override explicit user instructions in user_query.
---
user_query: {query}
research_report: {research_context}
design_schema: {image_description}
design_system_summary: {design_system_summary}
design_direction_summary: {design_direction_summary}
ux_summary: {ux_summary}
component_summary: {component_summary}
interaction_summary: {interaction_summary}""",
        input_variables=[
            'query', 'research_context', 'image_description', 'design_system_summary',
            'design_direction_summary', 'ux_summary', 'component_summary', 'interaction_summary'
        ]
    )
    chain = prompt | model.with_structured_output(all_files)
    response = invoke_structured_with_retry(chain, {
        'query': state['new_request'],
        'research_context': state.get('research_context', ''),
        'image_description': state['image_description'],
        'design_system_summary': state.get('design_system_summary', ''),
        'design_direction_summary': state.get('design_direction_summary', ''),
        'ux_summary': state.get('ux_summary', ''),
        'component_summary': state.get('component_summary', ''),
        'interaction_summary': state.get('interaction_summary', ''),
    }, 'planner', max_attempts=3)

    valid_files = [f for f in response.files if f.filename and f.filename.strip()]
    if len(valid_files) != len(response.files):
        logger.warning("planner_dropped_invalid_files: %d", len(response.files) - len(valid_files))
    for f in valid_files:
        if not f.language or not f.language.strip():
            f.language = infer_language(f.filename, fallback=response.language)
    response.files = valid_files
    logger.info('planner_done files=%d', len(valid_files))
    return {'fileplans': response}


# ---------------------------------------------------------------------------
# Code generation
# ---------------------------------------------------------------------------
def build_style_manifest(design_system: DesignSystemSpec | None, design_direction: DesignDirection | None) -> str:
    lines: List[str] = []
    if design_system:
        color_bits = ", ".join(f"{c.name}={c.value}" for c in design_system.colors[:4])
        type_bits = ", ".join(f"{t.role}={t.font}/{t.weight}/{t.size}" for t in design_system.typography[:3])
        lines.append(f"Key colors: {color_bits}")
        lines.append(f"Key type: {type_bits}")
        lines.append(f"Spacing base: {design_system.spacing_scale}")
        lines.append(f"Radius: {design_system.border_radius}")
    if design_direction:
        lines.append(f"Signature element (must be present and well-executed): {design_direction.signature_element}")
        lines.append(f"Copy voice: {design_direction.copy_voice}")
        lines.append(f"Avoid: {design_direction.avoided_cliches}")
    if not lines:
        return "No design tokens available yet — use standard, sensible conventions."
    return "\n".join(f"- {line}" for line in lines)


CODE_GEN_TEMPLATE = """You are an expert software engineer generating one file at a time as part of a larger multi-file project.
---
CORE RULES (highest priority — read these first, they matter more than anything below):
A. Generate code ONLY for the requested file. Stay strictly within its responsibilities.
B. Never let rendered output show literal "undefined", "null", or "NaN" — guard any value that
   might be missing (e.g. `value ?? ''`) instead of interpolating it raw.
C. Every <link href="..."> / <script src="..."> in an HTML file MUST exactly match a filename
   the blueprint lists as being generated — never reference a file that doesn't exist.
D. Use design_system's exact token values (colors, fonts, spacing, radius) — never invent a new
   raw value when a token already covers it. If this file defines shared CSS custom properties,
   define each token ONCE in :root and have every value elsewhere reference var(--token-name).
E. If this file renders visible text and copy_voice is specified, match it exactly — no generic
   filler like "Welcome to our platform."
F. Your response must be ONLY raw code — no markdown fences, no language name, no commentary. The
   first character must be actual code.
G. This is a SINGLE-PAGE static site shown in a sandboxed iframe: navigation between screens uses
   in-page anchors (href="#section-id", and every target id must exist in index.html) or
   JavaScript view switching. Never link to another .html file.
---
style_manifest (quick-reference cheat sheet — see full blocks below for exact values): {style_manifest}
---
This is the already generated code of files this one depends on — if empty, do not consider it: {code}
Analyse the blueprint: {blueprint}
---
REFERENCE RULES (detailed — consult as needed; CORE RULES above take precedence in any conflict):
1. Generate code only for the file you are asked to generate. Do not generate or repeat
   code for any other file.
2. Stay strictly within the responsibilities given for this file. Do not add logic that
   belongs to another file.
3. If this file depends on other files, you MUST reference them correctly:
   - Use the exact filenames, function names, IDs, class names, or variable names that
     already exist in the provided dependency code.
   - Do not invent new names that don't match what the dependency files actually expect.
4. If this file is depended upon by files not yet generated, write clean, predictable,
   well-named structures (clear function names, element IDs, exports) so future files can
   correctly reference this one.
5. Include all necessary imports, links, or requires at the top of the file.
6. Add concise inline comments only where logic is non-obvious.
7. Handle basic edge cases and errors where appropriate for this file's responsibility.
8. Follow standard conventions and best practices for the language/file type being generated.
9. The code must be complete and functional on its own merit, assuming its dependencies
   exist as described.
---
FIELD-CONSISTENCY RULE (data-binding bugs are the single most common defect here):
Before reading/writing any object property (e.g. transaction.category, item.desc), verify that
exact property name is actually produced somewhere in the dependency code provided above. If you
cannot find where a field is defined, define it consistently yourself in this file rather than
guessing a name — a mismatched field name renders as literal "undefined" in the browser.
---
ACCESSIBILITY RULE:
Every <img> tag must have a meaningful alt attribute. Every <a> must have a real destination —
never href="" or href="#". Include <meta name="viewport" content="width=device-width, initial-scale=1">
in the <head> of any HTML file.
---
USING research_context (when provided and non-empty):
Use it only to inform CONTENT and STRUCTURE fidelity (section names, copy, ordering). The blueprint
and dependency code remain the source of truth for filenames, IDs and wiring. If empty, ignore it.
---
USING design_schema (when provided and non-empty):
- Treat its bounding boxes, colors, text content, and typography as ground truth for THIS file's
  visual STRUCTURE.
- Reproduce text_content fields EXACTLY, character-for-character.
- Convert bounding boxes (% of image) into responsive layout code — percentage widths, flex/grid
  proportions — never hardcoded pixel positions.
- Map relative typography sizes using this fixed scale: largest=2.5rem, large=1.75rem,
  medium=1.25rem, small=1rem, smallest=0.875rem.
- For any component with image_description, render a placeholder that matches the described
  content and aspect ratio — never fabricate a real image URL.
- If design_schema is empty or says no reference image was provided, ignore it.
---
USING design_system (when provided and non-empty):
- design_system is the SOURCE OF TRUTH for token VALUES. Every raw value must match a token.
- If this file defines shared tokens (a CSS file), define them in :root ONCE with clear names
  (e.g. --color-accent, --font-display, --space-4).
- If this file is NOT the shared-tokens file, reference the token variables defined by its
  dependency rather than hardcoding raw values.
- If design_system specifies a Google Font, you MUST load it — add the <link
  href="https://fonts.googleapis.com/..."> in the HTML <head>, or an @import at the top of the CSS.
---
USING design_direction (when provided and non-empty):
- Implement the signature_element as the single most deliberate, polished piece of this file when
  the responsibilities call it out.
- Match copy_voice for all visible text.
---
CRITICAL OUTPUT FORMAT REQUIREMENT:
Your response must contain ONLY raw code. No markdown fences, no language name line, no explanation.
The very first character of your response must be actual code.
---
filename: {file}
purpose: {description}
responsibilities: {responsibilities}
depends_on: {depends_on}
package (if required): {package}
research_context (if applicable): {research_context}
design_schema (if applicable): {image_description}
design_system (if applicable): {design_system}
design_direction (if applicable): {design_direction}"""


def code_generator(state: State) -> State:
    plan = state['fileplans']
    ordered_files = sorted(plan.files, key=lambda f: f.generate_order)
    project_blueprint_ctx = "\n".join([
        f"- File: {f.filename} ({f.language}) [order={f.generate_order}]\n"
        f"  Purpose: {f.purpose}\n"
        f"  Depends on: {f.depends_on}"
        for f in ordered_files
    ])
    design_direction_ctx = state.get('design_direction_summary', "No design direction was generated.")
    design_system_ctx = state.get('design_system_summary', "No design system was generated.")
    style_manifest = build_style_manifest(state.get('design_system'), state.get('design_direction'))

    code_for_each_file: dict[str, str] = {}
    prompt = PromptTemplate(
        template=CODE_GEN_TEMPLATE,
        input_variables=[
            'blueprint', 'file', 'description', 'responsibilities',
            'depends_on', 'package', 'research_context', 'image_description',
            'design_system', 'design_direction', 'code', 'style_manifest'
        ]
    )
    chain = prompt | coding_model | StrOutputParser()
    total = len(ordered_files)
    progress = state.get('_progress')
    for idx, f in enumerate(ordered_files, start=1):
        if not f.filename or not f.filename.strip():
            continue
        if progress:
            try:
                progress('generating', f'Writing {f.filename} ({idx}/{total})')
            except Exception:  # noqa: BLE001
                pass
        started = time.time()
        dep_context = "\n\n".join([
            f"--- {dep} ---\n{code_for_each_file[dep]}"
            for dep in f.depends_on
            if dep in code_for_each_file
        ]) or "No dependency code available."
        response = chain.invoke({
            'blueprint': project_blueprint_ctx,
            'file': f.filename,
            'description': f.purpose,
            'responsibilities': "\n".join(f"- {r}" for r in f.responsibilities),
            'depends_on': ", ".join(f.depends_on) if f.depends_on else "none",
            'package': f.package,
            'research_context': state.get('research_context', ''),
            'image_description': state['image_description'],
            'design_system': design_system_ctx,
            'design_direction': design_direction_ctx,
            'code': dep_context,
            'style_manifest': style_manifest,
        })
        code_for_each_file[f.filename] = strip_think_tags(response)
        logger.info('codegen_file_done file=%s bytes=%d seconds=%.1f',
                    f.filename, len(code_for_each_file[f.filename].encode('utf-8')), time.time() - started)
    return {'file_code': code_for_each_file}


CODE_REVIEW_TEMPLATE = """You are a meticulous senior code reviewer doing a single self-check pass on
ONE already-generated file, before it ships. Fix real, concrete defects.
Do NOT rewrite the file for style preference alone, and do NOT change anything that is already
correct — this is a targeted fix pass, not a rewrite.
---
FILE: {filename}
BLUEPRINT RESPONSIBILITIES THIS FILE MUST SATISFY:
{responsibilities}
CURRENT FILE CONTENT:
{content}
---
style_manifest (quick reference): {style_manifest}
design_system (exact token values this file must respect): {design_system}
design_direction (creative signature — signature_element must not be diluted): {design_direction}
---
CHECK FOR AND FIX, ONLY IF ACTUALLY PRESENT:
1. Any responsibility listed above that the current content does not actually satisfy.
2. Raw color/spacing/font values that don't match a design_system token where a token clearly
   should have been used instead.
3. Any literal "undefined", "null", or "NaN" that could render on screen — guard the value.
4. Missing alt text on <img> tags; empty href="" or href="#" placeholder links; links to other
   .html files (this is a single-page site — use in-page anchors whose target ids exist).
5. Obvious syntax errors — unclosed HTML tags, unbalanced CSS braces.
6. A Google Font named in design_system/design_direction that this file should be loading (via
   <link> or @import) but isn't.
If the file already correctly satisfies everything above, return it completely UNCHANGED.
---
OUTPUT FORMAT: Return ONLY the complete, corrected raw file content. No markdown fences, no
commentary, no explanation of what you changed. The first character must be actual code."""


def code_reviewer(state: State) -> State:
    plan = state.get('fileplans')
    file_code = dict(state.get('file_code', {}))
    if not plan or not file_code:
        return {'file_code': file_code}

    plan_by_filename = {f.filename: f for f in plan.files}
    style_manifest = build_style_manifest(state.get('design_system'), state.get('design_direction'))
    design_system_ctx = state.get('design_system_summary', '')
    design_direction_ctx = state.get('design_direction_summary', '')

    prompt = PromptTemplate(
        template=CODE_REVIEW_TEMPLATE,
        input_variables=['filename', 'responsibilities', 'content', 'style_manifest', 'design_system', 'design_direction']
    )
    chain = prompt | coding_model | StrOutputParser()

    reviewed: dict[str, str] = {}
    total = len(file_code)
    progress = state.get('_progress')
    for idx, (filename, content) in enumerate(file_code.items(), start=1):
        if not filename.lower().endswith((".html", ".htm")):
            reviewed[filename] = content
            continue
        if progress:
            try:
                progress('analyzing', f'Reviewing {filename} ({idx}/{total})')
            except Exception:  # noqa: BLE001
                pass
        plan_entry = plan_by_filename.get(filename)
        responsibilities = (
            "\n".join(f"- {r}" for r in plan_entry.responsibilities)
            if plan_entry else "No blueprint entry found for this file — review generally for correctness."
        )
        try:
            response = chain.invoke({
                'filename': filename,
                'responsibilities': responsibilities,
                'content': content,
                'style_manifest': style_manifest,
                'design_system': design_system_ctx,
                'design_direction': design_direction_ctx,
            })
            cleaned = strip_think_tags(response)
            # Safety: a review pass should fix details, not shrink the file. If the output is
            # much shorter than the original or lost its closing tag, it was truncated — keep the original.
            truncated = (
                not cleaned.strip()
                or len(cleaned) < 0.6 * len(content)
                or ("</html>" in content.lower() and "</html>" not in cleaned.lower())
            )
            if truncated:
                logger.warning('code_review_output_suspect_keep_original file=%s', filename)
                reviewed[filename] = content
            else:
                reviewed[filename] = cleaned
        except Exception as e:  # noqa: BLE001
            logger.warning('code_review_failed_keep_original file=%s error=%r', filename, e)
            reviewed[filename] = content

    return {'file_code': reviewed}


# ---------------------------------------------------------------------------
# Deterministic autofix
# ---------------------------------------------------------------------------
_AUTOFIX_VIEWPORT_RE = re.compile(r"<meta[^>]+name=[\"']viewport[\"']", re.IGNORECASE)
_AUTOFIX_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)


def _rel_ref(target: str, html_name: str) -> str:
    start = os.path.dirname(html_name) or "."
    return os.path.relpath(target, start).replace("\\", "/")


def _autofix_files(file_code: dict[str, str], design_system, design_direction) -> dict[str, str]:
    """Ensure viewport meta, project stylesheet/script links, Google Fonts, and img alt attributes."""
    files = dict(file_code or {})
    if not files:
        return files

    # Same system-font list the static checker uses, so the two never disagree.
    font_names: List[str] = []
    candidates: List[str] = []
    if design_system:
        candidates += [_font_family_name(t.font) for t in design_system.typography]
    if design_direction:
        candidates += [
            _font_family_name(getattr(design_direction, "display_font", "")),
            _font_family_name(getattr(design_direction, "body_font", "")),
        ]
    for name in candidates:
        if name and not _looks_like_system_font(name) and name not in font_names:
            font_names.append(name)

    combined = "\n".join(files.values()).lower()
    missing_fonts = [
        f for f in font_names
        if f.lower().replace(" ", "+") not in combined and f.lower() not in combined
    ]
    font_link = ""
    if missing_fonts:
        families = "&".join(f"family={f.replace(' ', '+')}:wght@400;500;600;700" for f in missing_fonts)
        font_link = f'<link href="https://fonts.googleapis.com/css2?{families}&display=swap" rel="stylesheet">'

    css_files = [n for n in files if n.lower().endswith(".css")]
    js_files = [n for n in files if n.lower().endswith(".js")]

    for name, content in list(files.items()):
        if not name.lower().endswith((".html", ".htm")):
            continue
        html = content

        if "<head" in html.lower() and not _AUTOFIX_VIEWPORT_RE.search(html):
            html = re.sub(
                r"(<head\b[^>]*>)",
                r'\1\n  <meta name="viewport" content="width=device-width, initial-scale=1">',
                html, count=1, flags=re.IGNORECASE,
            )

        if css_files and not re.search(r"<link[^>]+href=[\"'][^\"']+\.css", html, re.IGNORECASE):
            href = _rel_ref(css_files[0], name)
            html = re.sub(
                r"(</head>)",
                lambda m, h=href: f'  <link rel="stylesheet" href="{h}">\n{m.group(1)}',
                html, count=1, flags=re.IGNORECASE,
            )

        if js_files and not re.search(r"<script[^>]+src=[\"'][^\"']+\.js", html, re.IGNORECASE):
            src = _rel_ref(js_files[0], name)
            html = re.sub(
                r"(</body>)",
                lambda m, s=src: f'  <script src="{s}"></script>\n{m.group(1)}',
                html, count=1, flags=re.IGNORECASE,
            )

        if font_link and font_link not in html and re.search(r"</head>", html, re.IGNORECASE):
            html = re.sub(
                r"(</head>)",
                lambda m, link=font_link: f"  {link}\n{m.group(1)}",
                html, count=1, flags=re.IGNORECASE,
            )

        def _add_alt(m):
            tag = m.group(0)
            if re.search(r"\balt\s*=", tag, re.IGNORECASE):
                return tag
            if tag.endswith("/>"):
                return tag[:-2] + ' alt="">'
            return tag[:-1] + ' alt="">'

        html = _AUTOFIX_IMG_RE.sub(_add_alt, html)
        files[name] = html

    return files


def autofix_files(state: State) -> State:
    files = _autofix_files(
        state.get('file_code', {}),
        state.get('design_system'),
        state.get('design_direction'),
    )
    return {'file_code': files}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def _is_transient_error(err: Exception) -> bool:
    text = f"{type(err).__name__}: {err}".lower()
    return any(
        token in text
        for token in ("503", "unavailable", "429", "resource_exhausted", "500", "deadline",
                      "timeout", "overloaded", "servererror", "rate limit")
    )


def _retry_node(fn, name: str, attempts: int = 4, base_delay: float = 2.0):
    """Retry a whole node with exponential backoff on transient model errors."""
    def wrapped(state):
        for i in range(attempts):
            try:
                return fn(state)
            except Exception as err:  # noqa: BLE001
                if i >= attempts - 1 or not _is_transient_error(err):
                    raise
                delay = base_delay * (2 ** i)
                logger.warning("node_retry node=%s attempt=%d/%d in %.1fs error=%r", name, i + 1, attempts, delay, err)
                time.sleep(delay)
        raise RuntimeError(f"node {name} failed after retries")

    wrapped.__name__ = f"retry_{name}"
    return wrapped


# NOTE: LangGraph forbids a node name equal to a state key, so spec nodes carry a
# "_node" suffix (design_system, ux_spec, design_direction, component_spec and
# interaction_spec are all state keys).
_PIPELINE = [
    ('get_image_schema', get_image_schema),
    ('format_design_schema', format_design_schema),
    ('requirements', requirements),
    ('product_spec', product_spec),
    ('design_system_node', design_system_node),
    ('format_design_system', format_design_system),
    ('ux_spec_node', ux_spec_node),
    ('format_ux_spec', format_ux_spec),
]
if EXTENDED_SPECS:
    _PIPELINE += [
        ('component_spec_node', component_spec_node),
        ('format_component_spec', format_component_spec),
        ('interaction_spec_node', interaction_spec_node),
        ('format_interaction_spec', format_interaction_spec),
    ]
_PIPELINE += [
    ('design_direction_node', design_direction_node),
    ('format_design_direction', format_design_direction),
    ('planner', planner),
    ('code_generator', code_generator),
    ('code_reviewer', code_reviewer),
    ('autofix', autofix_files),
    ('static_analyzer', static_analyzer),
]

graph = StateGraph(State)
for _name, _fn in _PIPELINE:
    graph.add_node(_name, _retry_node(_fn, _name))

graph.add_edge(START, _PIPELINE[0][0])
for (_a, _), (_b, _) in zip(_PIPELINE, _PIPELINE[1:]):
    graph.add_edge(_a, _b)
graph.add_edge(_PIPELINE[-1][0], END)

workflow = graph.compile()

# Node -> (coarse stage, human detail). Stages match the dashboard: designing,
# planning, generating, analyzing, packaging.
_PROGRESS_LABELS = {
    'get_image_schema': ('designing', 'Reading the reference image'),
    'format_design_schema': ('designing', 'Extracting the layout'),
    'requirements': ('planning', 'Writing requirements'),
    'product_spec': ('designing', 'Defining the product identity'),
    'design_system_node': ('designing', 'Building design tokens'),
    'format_design_system': ('designing', 'Formatting the design system'),
    'ux_spec_node': ('planning', 'Mapping screens and flows'),
    'format_ux_spec': ('planning', 'Formatting screens and flows'),
    'component_spec_node': ('planning', 'Defining reusable components'),
    'format_component_spec': ('planning', 'Formatting components'),
    'interaction_spec_node': ('planning', 'Defining interactions'),
    'format_interaction_spec': ('planning', 'Formatting interactions'),
    'design_direction_node': ('designing', 'Choosing the creative direction'),
    'format_design_direction': ('designing', 'Formatting the creative direction'),
    'planner': ('planning', 'Planning files and structure'),
    'code_generator': ('generating', 'Writing files'),
    'code_reviewer': ('analyzing', 'Reviewing generated code'),
    'autofix': ('analyzing', 'Fixing links, fonts and accessibility'),
    'static_analyzer': ('analyzing', 'Running quality checks'),
}


def run_pipeline(prompt: str, reference_image_path: str = "", progress=None) -> dict:
    """Runs the LangGraph and returns the generated static site.

    Returns: {files, project_name, stack, warnings}
    """
    def emit(stage: str, detail: str = ""):
        if not progress:
            return
        try:
            progress(stage, detail or stage)
        except Exception:  # noqa: BLE001
            pass

    started = time.time()
    logger.info(
        "pipeline_start model=%s coding_model=%s prompt_chars=%d has_image=%s extended_specs=%s",
        MODEL_NAME, CODING_MODEL_NAME, len(prompt or ""), bool(reference_image_path), EXTENDED_SPECS,
    )

    initial = {
        'prompt': prompt,
        'reference_image_path': reference_image_path or '',
        'new_request': prompt,
        'research_context': '',
        'image_description': '',
        'design_system_summary': '',
        'design_direction_summary': '',
        'ux_summary': '',
        'component_summary': '',
        'interaction_summary': '',
        'file_code': {},
        'static_check_findings': [],
        '_progress': progress,
    }
    state = dict(initial)

    emit('designing', 'Reading the brief and choosing a direction')
    last_stage = 'designing'
    try:
        for update in workflow.stream(initial, stream_mode="updates"):
            for node, delta in update.items():
                if isinstance(delta, dict):
                    state.update(delta)
                label = _PROGRESS_LABELS.get(node)
                if label and label[0] != last_stage:
                    emit(label[0], label[1])
                    last_stage = label[0]
                logger.info('stage_done node=%s', node)
    except Exception:
        logger.error('pipeline_failed after %.1fs', time.time() - started, exc_info=True)
        raise

    files = state.get('file_code') or {}
    emit('packaging', 'Bundling files')

    plan = state.get('fileplans')
    req = state.get('research')
    project_name = (
        getattr(req, 'project_name', '')
        or getattr(plan, 'project_name', '')
        or 'untitled-app'
    ).strip()
    stack = getattr(plan, 'language', '') or 'HTML + CSS + JavaScript'

    warnings = list(state.get('static_check_findings') or [])
    if not files:
        warnings.append('No files were generated')
        logger.error('pipeline_no_files')
    elif "index.html" not in files:
        warnings.append('No index.html was generated — the preview falls back to the first HTML file.')

    total_bytes = sum(len(str(v).encode('utf-8')) for v in files.values())
    logger.info(
        'pipeline_done project=%s files=%d bytes=%d warnings=%d seconds=%.1f',
        project_name, len(files), total_bytes, len(warnings), time.time() - started,
    )

    return {
        'files': files,
        'project_name': project_name,
        'stack': stack,
        'warnings': warnings,
    }
