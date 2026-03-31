function showSection(id){

let sections=document.querySelectorAll(".section")

sections.forEach(s=>{
s.classList.remove("active")
})

document.getElementById(id).classList.add("active")

}
function predict(){

let file = document.getElementById("imageInput").files[0];

if(!file){
alert("Please upload an image");
return;
}

let formData = new FormData();
formData.append("image", file);

// 🔥 Load image and simulate GradCAM
let reader = new FileReader();

reader.onload = function(e){

let imgSrc = e.target.result;

// Show original image
document.getElementById("originalImg").src = imgSrc;

// 🔥 DRAW HEATMAP
simulateGradCAM(imgSrc);

};

// ⚠ IMPORTANT → MUST BE AFTER onload
reader.readAsDataURL(file);


// Backend call (optional — keep or remove)
fetch("/predict",{
method:"POST",
body:formData
})
.then(res=>res.json())
.then(data=>{

document.getElementById("prediction").innerText =
"Prediction: " + data.prediction;

document.getElementById("confidence").innerText =
"Confidence: " + data.confidence + "%";

// 🔥 REMOVE THIS LINE COMPLETELY
// document.getElementById("gradcamImg").src = ...

// Switch tab
showSection('visual');

})
.catch(err=>{
console.log("Backend not needed for demo");
showSection('visual');
});

}
function simulateGradCAM(imageSrc){

let canvas = document.getElementById("gradcamCanvas");
let ctx = canvas.getContext("2d");

let img = new Image();
img.src = imageSrc;

img.onload = function(){

// ✅ FORCE SIZE (VERY IMPORTANT)
canvas.width = 300;
canvas.height = 300;

// Draw image
ctx.drawImage(img, 0, 0, 300, 300);

// Create gradient heatmap
let gradient = ctx.createRadialGradient(
150, 150, 20,   // center
150, 150, 150   // outer
);

// 🔥 SAME COLORS AS YOUR IMAGE
gradient.addColorStop(0, "rgba(255,0,0,0.6)");   // red
gradient.addColorStop(0.3, "rgba(255,255,0,0.5)"); // yellow
gradient.addColorStop(0.6, "rgba(0,255,255,0.4)"); // cyan
gradient.addColorStop(1, "rgba(0,0,255,0.3)");   // blue

ctx.fillStyle = gradient;
ctx.fillRect(0, 0, canvas.width, canvas.height);

console.log("GradCAM DRAWN ✅");

};

}