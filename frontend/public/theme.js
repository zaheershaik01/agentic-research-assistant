try {
  const saved = localStorage.getItem("ara-theme");
  if (saved) document.documentElement.dataset.theme = saved;
} catch {}
