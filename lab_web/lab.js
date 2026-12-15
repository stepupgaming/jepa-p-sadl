// Shared helper for lab apps. Include with <script src="/lab.js"></script>.
// Lab.app is the folder name. State lives on the server so the task checker can read it.
const Lab = {
  app: location.pathname.split("/")[1],
  async load() { return (await fetch(`/api/${Lab.app}/state`)).json(); },
  async save(state) { await fetch(`/api/${Lab.app}/state`, { method: "PUT", body: JSON.stringify(state) }); },
  async event(type, data = {}) {
    await fetch(`/api/${Lab.app}/event`, { method: "POST", body: JSON.stringify({ at: new Date().toISOString(), type, ...data }) });
  },
};
