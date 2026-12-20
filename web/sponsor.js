// PawBoost sponsor cards: rescuers create a card with a pet's needs; supporters "sponsor" through a
// simulated checkout. No backend: user cards and demo pledges live in this browser's localStorage.

const NEEDS = [
  { id: "vaccines", label: "Vaccinations", cost: 80 },
  { id: "neuter", label: "Spay / neuter", cost: 150 },
  { id: "vet", label: "Vet check-up", cost: 60 },
  { id: "food", label: "Food for a month", cost: 50 },
  { id: "deworm", label: "Deworming and flea care", cost: 30 },
];
const DEMO_PETS = [
  { id: "demo-1", demo: true, name: "Mochi", species: "cat", age: "6–12 months", art: "img/cat.svg",
    story: "Shy at first, then the loudest purr in the shelter. Gets along with other cats.",
    needs: ["vaccines", "neuter"], raised: 120 },
  { id: "demo-2", demo: true, name: "Bobo", species: "dog", age: "1–3 years", art: "img/dog.svg",
    story: "Rescued from a construction site. Walks well on a lead and loves car rides.",
    needs: ["vet", "deworm", "food"], raised: 40 },
  { id: "demo-3", demo: true, name: "Kiki", species: "dog", age: "Under 6 months", art: "img/puppy.svg",
    story: "One of a litter of five. Playful, curious and already learning to sit.",
    needs: ["vaccines", "deworm"], raised: 95 },
];
const AMOUNTS = [10, 25, 50, 100];
const STORE = "pawboost:cards:v1";
const PLEDGES = "pawboost:pledges:v1";
// Simple abuse guard for the demo: at most this many sponsorships per minute from one browser.
const MAX_PER_MINUTE = 5;

const $ = (id) => document.getElementById(id);
const load = (key, fallback) => {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
};
const save = (key, value) => {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
};

const goalOf = (pet) => NEEDS.filter((n) => pet.needs.includes(n.id)).reduce((s, n) => s + n.cost, 0);
const raisedOf = (pet) => (pet.raised || 0) + (load(PLEDGES, {})[pet.id] || 0);
const allPets = () => [...load(STORE, []), ...DEMO_PETS];

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  node.append(...children.filter(Boolean));
  return node;
}

function cardNode(pet, { preview = false } = {}) {
  const goal = goalOf(pet);
  const raised = Math.min(raisedOf(pet), goal);
  const photo = el("div", { class: "photo" });
  if (pet.photo) photo.append(el("img", { src: pet.photo, alt: `Photo of ${pet.name || "the pet"}` }));
  else photo.append(el("img", { class: "art", src: pet.art || (pet.species === "cat" ? "img/cat.svg" : "img/dog.svg"),
    alt: `Illustration standing in for ${pet.name || "the pet"}'s photo` }));
  if (Number.isFinite(pet.score)) photo.append(el("span", { class: "badge", text: `Photo appeal ${pet.score}/100` }));
  if (pet.demo) photo.append(el("span", { class: "tag", text: "Demo pet" }));

  const needs = el("ul", { class: "needs" },
    ...NEEDS.filter((n) => pet.needs.includes(n.id)).map((n) => el("li", { text: `${n.label}: RM ${n.cost}` })));
  const bar = el("div", { class: "progress", role: "progressbar", "aria-valuemin": "0",
    "aria-valuemax": String(goal), "aria-valuenow": String(raised), "aria-label": "Amount raised" }, el("div"));
  bar.firstChild.style.width = goal ? `${(100 * raised) / goal}%` : "0";
  const funded = goal > 0 && raised >= goal;

  const body = el("div", { class: "body" },
    el("h3", { text: pet.name || "Pet name" }),
    el("p", { class: "meta", text: `${pet.species === "cat" ? "Cat" : "Dog"} · ${pet.age}` }),
    pet.story ? el("p", { class: "story", text: pet.story }) : null,
    needs, bar,
    el("p", { class: "raised", text: funded ? `Fully funded: RM ${goal} 🎉` : `RM ${raised} raised of RM ${goal}` }),
  );
  if (!preview) {
    const btn = el("button", { class: "again", type: "button", text: funded ? "Fully funded" : `Sponsor ${pet.name}` });
    btn.disabled = funded || goal === 0;
    btn.addEventListener("click", () => openCheckout(pet));
    body.append(btn);
    if (!pet.demo) {
      const rm = el("button", { class: "remove", type: "button", text: "Remove this card" });
      rm.addEventListener("click", () => {
        save(STORE, load(STORE, []).filter((p) => p.id !== pet.id));
        renderGallery();
      });
      body.append(rm);
    }
  }
  return el("article", { class: "pet-card" }, photo, body);
}

function renderGallery() {
  $("gallery").replaceChildren(...allPets().map((p) => cardNode(p)));
}

// ---- create a card ----------------------------------------------------------

let draft = { name: "", species: "dog", age: "Under 6 months", story: "", needs: ["vaccines", "vet"], photo: null, score: undefined };

function renderPreview() {
  $("preview").replaceChildren(cardNode(draft, { preview: true }));
}

function readForm() {
  draft.name = $("name").value.trim();
  draft.species = $("species").value;
  draft.age = $("age").value;
  draft.story = $("story").value.trim();
  draft.needs = NEEDS.filter((n) => $(`need-${n.id}`).checked).map((n) => n.id);
  renderPreview();
}

function shrinkPhoto(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement("canvas");
      c.width = Math.round(img.naturalWidth * scale);
      c.height = Math.round(img.naturalHeight * scale);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(img.src);
      resolve(c.toDataURL("image/jpeg", 0.85));
    };
    img.onerror = () => reject(new Error("That file couldn't be opened as an image."));
    img.src = URL.createObjectURL(file);
  });
}

function setupForm() {
  $("needs").append(...NEEDS.map((n) => el("label", { class: "check" },
    Object.assign(el("input", { type: "checkbox", id: `need-${n.id}` }), { checked: draft.needs.includes(n.id) }),
    el("span", { text: `${n.label} (RM ${n.cost})` }))));
  for (const id of ["name", "species", "age", "story"]) $(id).addEventListener("input", readForm);
  $("needs").addEventListener("change", readForm);

  // A photo handed over from the photo checker.
  try {
    const handed = JSON.parse(sessionStorage.getItem("pawboost:draft-photo"));
    if (handed?.photo) {
      draft.photo = handed.photo;
      draft.score = handed.score;
      $("photo-hint").textContent = handed.blurry
        ? "Photo from the photo checker. It looked blurry, so consider retaking it."
        : `Photo from the photo checker (appeal ${handed.score}/100).`;
    }
  } catch { /* nothing handed over */ }

  $("photo").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      draft.photo = await shrinkPhoto(file);
      draft.score = undefined; // not checked yet
      $("photo-hint").textContent = "New photo. Run it through the photo checker to add an appeal score.";
      renderPreview();
    } catch (err) { $("form-error").textContent = err.message; }
  });

  $("card-form").addEventListener("submit", (e) => {
    e.preventDefault();
    readForm();
    const problem = !draft.name ? "Give the pet a name."
      : draft.needs.length === 0 ? "Pick at least one need, so supporters see a goal."
      : !draft.photo ? "Add a photo. Cards with photos get far more attention." : "";
    $("form-error").textContent = problem;
    if (problem) return;
    const cards = load(STORE, []);
    const card = { ...draft, id: `card-${Date.now()}` };
    if (!save(STORE, [card, ...cards])) {
      $("form-error").textContent = "This browser's storage is full. Remove a card and try again.";
      return;
    }
    sessionStorage.removeItem("pawboost:draft-photo");
    $("card-form").reset();
    draft = { ...draft, name: "", story: "", photo: null, score: undefined };
    // reset() clears the checkboxes too, so keep them in step with the needs the preview shows.
    for (const n of NEEDS) $(`need-${n.id}`).checked = draft.needs.includes(n.id);
    $("species").value = draft.species;
    $("age").value = draft.age;
    $("photo-hint").textContent = "Card added. Make another, or sponsor one above.";
    renderPreview();
    renderGallery();
    $("gallery-title").scrollIntoView({ behavior: "smooth" });
  });
  renderPreview();
}

// A short shower of paw prints when a card reaches its goal. Skipped for people who prefer less motion.
function celebrate() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const layer = el("div", { class: "celebrate", "aria-hidden": "true" });
  for (let i = 0; i < 24; i++) {
    const paw = el("img", { src: "img/paw.svg", alt: "" });
    paw.style.left = `${Math.random() * 100}%`;
    paw.style.animationDelay = `${Math.random() * 0.8}s`;
    paw.style.setProperty("--spin", `${Math.round(Math.random() * 360)}deg`);
    layer.append(paw);
  }
  document.body.append(layer);
  setTimeout(() => layer.remove(), 3000);
}

// ---- simulated checkout ----------------------------------------------------

let current = null;
let chosen = null;

function openCheckout(pet) {
  current = pet;
  chosen = null;
  $("checkout-title").textContent = `Sponsor ${pet.name}`;
  $("custom").value = "";
  $("checkout-error").textContent = "";
  const remaining = goalOf(pet) - raisedOf(pet);
  $("amounts").replaceChildren(...AMOUNTS.filter((a) => a <= Math.max(remaining, AMOUNTS[0])).map((a) => {
    const b = el("button", { type: "button", "aria-pressed": "false", text: `RM ${a}` });
    b.addEventListener("click", () => {
      chosen = a;
      $("custom").value = "";
      [...$("amounts").children].forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    });
    return b;
  }));
  $("checkout").showModal();
}

function recentCount() {
  const now = Date.now();
  const times = load("pawboost:recent:v1", []).filter((t) => now - t < 60_000);
  return { times, count: times.length };
}

$("checkout-form").addEventListener("submit", (e) => {
  if (e.submitter?.value !== "confirm") return; // closed with ×
  const custom = Number($("custom").value);
  const amount = $("custom").value ? custom : chosen;
  let problem = "";
  if (!amount) problem = "Choose an amount.";
  else if (!Number.isInteger(amount) || amount < 1 || amount > 500) problem = "Enter a whole amount from RM 1 to RM 500.";
  const { times, count } = recentCount();
  if (!problem && count >= MAX_PER_MINUTE) problem = "That's a lot of sponsorships in a minute. Please wait a moment and try again.";
  if (problem) {
    e.preventDefault();
    $("checkout-error").textContent = problem;
    return;
  }
  const wasFunded = raisedOf(current) >= goalOf(current);
  const pledges = load(PLEDGES, {});
  pledges[current.id] = (pledges[current.id] || 0) + amount;
  save(PLEDGES, pledges);
  save("pawboost:recent:v1", [...times, Date.now()]);
  renderGallery();
  const nowFunded = !wasFunded && raisedOf(current) >= goalOf(current);
  $("gallery-title").textContent = nowFunded
    ? `${current.name} is fully funded! Thank you for helping (demo).`
    : `Thank you! RM ${amount} pledged to ${current.name} (demo).`;
  if (nowFunded) celebrate();
  setTimeout(() => { $("gallery-title").textContent = "Pets looking for sponsors"; }, 4000);
});

// Clears demo pledges (not the cards you made), so the funding flow can be shown again.
$("reset-demo").addEventListener("click", () => {
  localStorage.removeItem(PLEDGES);
  localStorage.removeItem("pawboost:recent:v1");
  renderGallery();
  $("gallery-title").textContent = "Demo pledges reset.";
  setTimeout(() => { $("gallery-title").textContent = "Pets looking for sponsors"; }, 3000);
});

renderGallery();
setupForm();
if (location.hash === "#new") $("new").scrollIntoView();
