const $ = (id) => document.getElementById(id);
let avatar = null;

function add(text, kind) {
  const box = document.createElement("p");
  box.className = kind;
  box.textContent = text;
  $("chat").append(box);
  box.scrollIntoView({ block: "end", behavior: "smooth" });
  return box;
}

async function call(path, options) {
  const response = await fetch(path, options).catch(() => { throw new Error("The server can't be reached."); });
  const data = await response.json().catch(() => ({}));
  if (!response.ok && !data.problems) throw new Error(data.error ?? "Something went wrong. Try again.");
  return data;
}

async function upload(files) {
  if (!files.length) return;
  const body = new FormData(), wait = add("Reading the documents", "note");
  for (const file of files) body.append("file", file);
  try {
    const { added, problems } = await call("/files", { method: "POST", body });
    wait.remove();
    for (const name of added) { const item = document.createElement("li"); item.textContent = name; $("added").append(item); }
    if (added.length) add(`Ready. Ask me about ${added.join(", ")}.`, "answer");
    for (const problem of problems) add(problem, "error");
  } catch (error) { wait.remove(); add(error.message, "error"); }
}

$("files").onchange = async (event) => { await upload([...event.target.files]); event.target.value = ""; };
$("drop").ondragover = (event) => { event.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (event) => { event.preventDefault(); $("drop").classList.remove("over"); upload([...event.dataTransfer.files]); };

$("form").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("question").value.trim(), button = $("form").querySelector("button");
  if (!question) return;
  avatar?.stop();
  add(question, "question");
  $("question").value = "";
  button.disabled = true;
  const wait = add("Thinking", "note");
  try {
    const { answer, audio } = await call("/questions", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, voice: $("voice").value, sound: $("sound").checked }),
    });
    wait.remove();
    add(answer, "answer");
    if (audio && avatar) await avatar.speak(audio).catch((error) => console.warn("No sound", error));
  } catch (error) { wait.remove(); add(error.message, "error"); }
  button.disabled = false;
  $("question").focus();
};

$("sound").onchange = () => { if (!$("sound").checked) avatar?.stop(); };
$("voice").value = localStorage.getItem("voice") ?? "female";
$("voice").onchange = () => { localStorage.setItem("voice", $("voice").value); avatar?.choose($("voice").value); };
add("Hello! Add a document, then ask me about it.", "answer");

// The page still works as a text chat when 3D isn't available.
import("./avatar.js").then(({ Avatar }) => { avatar = new Avatar($("avatar")); return avatar.choose($("voice").value); })
  .catch((error) => { console.warn("No 3D avatar", error); $("avatar").hidden = true; });
