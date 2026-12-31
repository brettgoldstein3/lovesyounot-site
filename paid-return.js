// This page has no access to Stripe. Only the report's own backend can unlock it.
(() => {
  try {
    const id = sessionStorage.getItem('lyn-checkout-tab');
    if (!id) {
      const paying = JSON.parse(sessionStorage.getItem('lyn-paying') || 'null');
      const opened = JSON.parse(sessionStorage.getItem('lyn-opened') || 'null');
      if (typeof paying?.token !== 'string' || !/^[a-f0-9]{64}$/.test(paying.token) ||
          opened?.token !== paying.token || opened.shared) return;
      // The app will restore the exact report and ask the server to check payment.
      try { sessionStorage.setItem('lyn-paying', JSON.stringify({ ...paying, returned: true })); } catch { /* Still reopen. */ }
      location.replace('/');
      return;
    }
    if (!/^[a-f0-9-]{36}$/.test(id)) return;
    const channel = new BroadcastChannel('lyn-checkout-' + id);
    const timeout = setTimeout(() => channel.close(), 10000);
    channel.onmessage = event => {
      if (event.data !== 'report-open') return;
      clearTimeout(timeout);
      channel.close();
      // Some browsers decline to close tabs. Leave a usable screen in that case.
      document.getElementById('return-title').textContent = 'Your report is open';
      document.getElementById('return-hint').textContent = 'Switch to your original Loves You Not tab to keep reading.';
      window.close();
    };
    channel.postMessage('return');
  } catch { /* Storage unavailable. Keep the recovery screen usable. */ }
})();
