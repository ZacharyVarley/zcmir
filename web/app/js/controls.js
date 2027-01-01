/** Pose nudges from keyboard, wheel, and pointer — dest-pixel units. */

/** Whether a key press belongs to what has the focus: a text field, an open dialog, or a checkbox,
 *  switch or slider for the keys that work it. Otherwise it is a shortcut. */
export function typingTarget(ev) {
  const el = ev.target;
  if (!el?.tagName) return false;
  if (el.isContentEditable || el.closest("dialog")) return true;
  if (el.tagName === "TEXTAREA" || el.tagName === "SELECT") return true;
  if (el.tagName === "BUTTON" || el.tagName === "SUMMARY") return ev.key === " " || ev.key === "Enter";
  if (el.tagName !== "INPUT") return false;
  if (!["checkbox", "radio", "range"].includes(el.type)) return true;
  return ev.key === " " || ev.key === "Enter" || ev.key.startsWith("Arrow") || ev.key === "Home" || ev.key === "End" || ev.key.startsWith("Page");
}

const KEY = {
  ArrowLeft: ["tx", -1], ArrowRight: ["tx", 1],
  ArrowUp: ["ty", -1], ArrowDown: ["ty", 1],
  q: ["th", -0.015], e: ["th", 0.015], Q: ["th", -0.015], E: ["th", 0.015],
  w: ["sg", 0.02], s: ["sg", -0.02], W: ["sg", 0.02], S: ["sg", -0.02],
  a: ["al", -0.02], d: ["al", 0.02], A: ["al", -0.02], D: ["al", 0.02],
  z: ["ga", -0.02], x: ["ga", 0.02], Z: ["ga", -0.02], X: ["ga", 0.02],
  ",": ["px", -0.002], ".": ["px", 0.002],
  "[": ["py", -0.002], "]": ["py", 0.002],
};

export function keyNudge(ev, group) {
  const spec = KEY[ev.key];
  if (!spec) return null;
  if ((spec[0] === "px" || spec[0] === "py") && group !== "homography") return null;
  let k = 1;
  if (ev.shiftKey) k = 4;
  if (ev.altKey) k = 0.25;
  return { [spec[0]]: spec[1] * k };
}

export function wheelNudge(ev) {
  const d = Math.sign(ev.deltaY) || 0;
  if (!d) return null;
  if (ev.shiftKey) return { sg: -d * 0.025 };
  if (ev.altKey) return { al: d * 0.02 };
  if (ev.ctrlKey || ev.metaKey) return { tx: d * 4 };
  return { th: d * 0.02 };
}

export function dragNudge(dx, dy, ev, group) {
  if (ev.buttons === 2 || ev.ctrlKey || ev.metaKey) {
    if (group === "homography") return { px: dx * 0.00015, py: dy * 0.00015 };
    return { al: dx * 0.0025, ga: dy * 0.0025 };
  }
  if (ev.shiftKey) return { th: dx * 0.004 };
  if (ev.altKey) return { sg: -dy * 0.003 };
  return { tx: dx, ty: dy };
}

export function applyNudge(tan, delta) {
  for (const k of Object.keys(delta)) tan[k] = (tan[k] || 0) + delta[k];
}

/** The help dialog: [section, [[keys, what they do]]]; `backquotes` mark a key cap. */
export const HELP = [
  ["Steps", [
    ["`A`", "Auto; in stack mode, register the stack"], ["`D`", "detect keypoints"], ["`G`", "refine the pose"], ["`H`", "brute force"], ["`Esc`", "stop the running step"],
    ["`Ctrl` `Z`", "undo (with Shift: redo)"],
  ]],
  ["Overlay", [
    ["wheel, pinch", "zoom"], ["drag", "pan; in swipe view, the divider"], ["double-click", "fit"],
    ["`V`", "the next way to show both images (Shift: the previous)"], ["`O` `M` `F`", "both images, moving alone, fixed alone"],
  ]],
  ["Maps", [
    ["click, tap", "preview the pose of a cell (Shift: the exact cell, not the local peak)"],
    ["`Enter` `Esc`", "apply or cancel the preview"], ["double-click", "apply at once"], ["wheel, pinch", "zoom"],
  ]],
  ["Views", [
    ["`1` … `4`", "keypoints, maps, score, brute force"], ["`5`", "slices (stack)"], ["`L`", "log"], ["`?`", "this help"],
  ]],
  ["Edit pose, when it is on", [
    ["drag", "move; a corner or a control point on its own"], ["two fingers", "move, turn and scale"],
    ["`Shift` drag", "turn"], ["`Alt` drag", "scale"], ["`Ctrl` drag", "perspective (affine: shear)"],
    ["wheel", "turn; with Shift, scale"],
    ["`←` `↑` `→` `↓`", "move"], ["`Q` `E`", "turn"], ["`W` `S`", "scale"], ["`A` `D` `Z` `X`", "stretch and shear"],
    ["`,` `.` `[` `]`", "perspective"], ["`Shift` `Alt`", "with any of these keys: 4× or ¼ of the step"],
  ]],
  ["Stack", [
    ["`←` `→`", "previous and next slice"], ["`Home` `End`", "first and last slice"], ["`Space`", "play"],
  ]],
  ["Images", [
    ["drop, `Ctrl` `V`", "open: two together are moving, then fixed"],
  ]],
];
