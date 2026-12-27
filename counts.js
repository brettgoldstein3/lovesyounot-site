// The switch for optional usage counts, on the privacy page. It keeps the same choice as src/services/stats.ts, under the same names, and sends nothing.
const part = document.getElementById('counts'), box = part?.querySelector('input'), YES = 'lyn-stats';
const isOn = () => { try { return localStorage.getItem(YES) === 'yes'; } catch { return false; } };
if (box) {
  box.checked = isOn(); part.hidden = false;
  box.addEventListener('change', () => {
    try {
      if (box.checked) localStorage.setItem(YES, 'yes');
      else { localStorage.removeItem(YES); localStorage.removeItem('lyn-stats-day'); sessionStorage.removeItem('lyn-stats-visit'); }
    } catch { /* a browser that keeps nothing */ }
    box.checked = isOn(); // shows what was really kept
  });
  window.addEventListener('pageshow', () => { box.checked = isOn(); });
}
