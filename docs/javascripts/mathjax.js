// MathJax configuration for pymdownx.arithmatex in generic mode.
// Arithmatex wraps maths in \(...\) and \[...\] inside .arithmatex spans, so the
// delimiters below must match what it emits.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};
