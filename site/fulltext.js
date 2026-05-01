(function () {
  const mount = document.getElementById("articleMount");
  const toc = document.getElementById("articleToc");
  if (!mount) return;

  mount.innerHTML = window.KAN_ARTICLE_HTML || "<p>Article content has not been generated.</p>";

  if (!toc) return;
  const headings = Array.from(mount.querySelectorAll("h2, h3"));
  const major = headings.filter((heading) => heading.tagName === "H2").slice(0, 18);
  toc.innerHTML = "";
  major.forEach((heading) => {
    if (!heading.id) return;
    const link = document.createElement("a");
    link.href = `#${heading.id}`;
    link.textContent = heading.textContent;
    toc.append(link);
  });

  function typeset(attempt = 0) {
    if (window.MathJax?.typesetPromise) {
      window.MathJax.typesetPromise([mount]);
      return;
    }
    if (attempt < 20) window.setTimeout(() => typeset(attempt + 1), 250);
  }

  typeset();
})();
