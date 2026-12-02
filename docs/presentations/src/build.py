"""Build the self-contained deck: embed each logo once and point every <img> at it."""
import sys
logo_dir = sys.argv[1]
src = sys.argv[2] if len(sys.argv) > 2 else "src/deck.html"
out = sys.argv[3] if len(sys.argv) > 3 else "sdd-ml-regression-status.html"
h = open(src, encoding="utf-8").read()
full = open(f"{logo_dir}/full.b64").read().strip()
rev = open(f"{logo_dir}/rev.b64").read().strip()
h = h.replace('src="{{LOGO_FULL}}"', 'data-logo="full"').replace('src="{{LOGO_REV}}"', 'data-logo="rev"')
inject = ("<script>(function(){var L={full:'data:image/png;base64," + full + "',rev:'data:image/png;base64," + rev +
          "'};document.querySelectorAll('img[data-logo]').forEach(function(i){i.src=L[i.dataset.logo];});})();</script>\n<script>")
h = h.replace("<script>\n(function(){", inject + "\n(function(){", 1)
assert "{{" not in h
open(out, "w", encoding="utf-8").write(h)
print(len(h))
