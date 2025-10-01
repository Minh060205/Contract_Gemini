const form = document.getElementById("formUpload");
const imgResult = document.getElementById("resultImg");
const jsonBox = document.getElementById("jsonBox");
const dlBtn = document.getElementById("downloadBtn");
const runBtn = document.getElementById("runBtn");

const cccdInput = document.getElementById("cccd");
const contractInput = document.getElementById("contract");
const cccdPreview = document.getElementById("cccdPreview");
const contractPreview = document.getElementById("contractPreview");

// hiển thị preview ngay khi chọn file, không gửi server
function previewImage(input, imgEl) {
  const file = input.files && input.files[0];
  if (!file) { imgEl.removeAttribute("src"); return; }
  const reader = new FileReader();
  reader.onload = e => { imgEl.src = e.target.result; };
  reader.readAsDataURL(file);
}
cccdInput.addEventListener("change", () => previewImage(cccdInput, cccdPreview));
contractInput.addEventListener("change", () => previewImage(contractInput, contractPreview));

// disable download cho đến khi có kết quả
function disableDownload() {
  dlBtn.href = "#";
  dlBtn.classList.add("disabled");
  dlBtn.setAttribute("aria-disabled", "true");
}
function enableDownload(url) {
  dlBtn.href = url;
  dlBtn.classList.remove("disabled");
  dlBtn.removeAttribute("aria-disabled");
}

disableDownload();

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  // chỉ xử lý khi đã có 2 file
  if (!cccdInput.files.length || !contractInput.files.length) {
    jsonBox.textContent = "Thiếu CCCD hoặc Hợp đồng.";
    return;
  }

  const fd = new FormData(form);
  imgResult.src = "";
  jsonBox.textContent = "Đang trích xuất...";
  disableDownload();
  runBtn.disabled = true;

  try {
    const res = await fetch("/process", { method: "POST", body: fd });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "Lỗi không xác định");

    jsonBox.textContent = JSON.stringify(data.info, null, 2);
    const url = data.download + "?t=" + Date.now();
    imgResult.src = url;
    enableDownload(data.download);
  } catch (err) {
    jsonBox.textContent = "Lỗi: " + err.message;
  } finally {
    runBtn.disabled = false;
  }
});
