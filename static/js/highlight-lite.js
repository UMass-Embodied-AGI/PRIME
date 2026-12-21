(function () {
  var KW = /\b(def|return|import|from|as|for|in|if|else|elif|while|with|try|except|print|int|float|True|False|None)\b/g;
  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function highlightLine(line) {
    var cmtIdx = -1, inS = false, q = "";
    for (var i = 0; i < line.length; i++) {
      var ch = line[i];
      if (inS) {
        if (ch === "\\" && i + 1 < line.length) { i++; continue; }
        if (ch === q) inS = false;
      } else {
        if (ch === "'" || ch === '"') { inS = true; q = ch; }
        else if (ch === "#") { cmtIdx = i; break; }
      }
    }
    var code = cmtIdx >= 0 ? line.slice(0, cmtIdx) : line;
    var cmt = cmtIdx >= 0 ? line.slice(cmtIdx) : "";
    var out = "", idx = 0;
    var strRe = /('(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")/g, m;
    while ((m = strRe.exec(code)) !== null) {
      out += tintChunk(code.slice(idx, m.index));
      out += '<span class="tok-str">' + esc(m[0]) + "</span>";
      idx = m.index + m[0].length;
    }
    out += tintChunk(code.slice(idx));
    if (cmt) out += '<span class="tok-cmt">' + esc(cmt) + "</span>";
    return out;
  }
  function tintChunk(s) {
    var e = esc(s);
    e = e.replace(KW, '<span class="tok-kw">$1</span>');
    e = e.replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');
    return e;
  }
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".codebox pre.sp-code:not(.sp-out)").forEach(function (pre) {
      var raw = pre.textContent || "";
      pre.innerHTML = raw.split("\n").map(highlightLine).join("\n");
    });
  });
})();
