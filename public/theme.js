(function () {
  try {
    var saved = window.localStorage.getItem("qchat_color_scheme");
    if (saved === "light" || saved === "dark") {
      var meta = document.querySelector('meta[name="color-scheme"]');
      if (meta) meta.setAttribute("content", saved);
    }
  } catch (e) {
    /* Storage blocked; system default applies */
  }
})();
