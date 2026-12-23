// Filters and search. Without JavaScript the controls stay hidden and every test is listed.
const controls = document.querySelector(".controls");
const tests = [...document.querySelectorAll(".test")];
const buttons = [...document.querySelectorAll("[data-filter]")];
const search = document.querySelector("#search");
const status = document.querySelector("#status");
const empty = document.querySelector(".empty");
let filter = "all";

function update() {
  const text = search.value.trim().toLowerCase();
  let shown = 0;
  for (const test of tests) {
    const match =
      (filter === "all" || test.dataset.verdict === filter) &&
      test.dataset.name.toLowerCase().includes(text);
    test.hidden = !match;
    shown += match;
  }
  empty.hidden = shown > 0;
  status.textContent = `Showing ${shown} of ${tests.length} tests`;
}

for (const button of buttons) {
  button.addEventListener("click", () => {
    filter = button.dataset.filter;
    for (const other of buttons) other.setAttribute("aria-pressed", String(other === button));
    update();
  });
}
search.addEventListener("input", update);
document.querySelector("#reset").addEventListener("click", () => {
  search.value = "";
  buttons[0].click();
  search.focus();
});
controls.hidden = false;
