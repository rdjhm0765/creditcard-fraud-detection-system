const form = document.getElementById("fraudForm");
const resultDiv = document.getElementById("result");
const spinner = document.getElementById("spinner");
const toggle = document.getElementById("themeToggle");

form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const amount = document.getElementById("amount").value;
    const time = document.getElementById("time").value;

    resultDiv.innerHTML = "";
    spinner.classList.remove("hidden");

    try {
        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                Amount: parseFloat(amount),
                Time: parseFloat(time)
            })
        });

        const data = await response.json();
        spinner.classList.add("hidden");

        if (data.error) {
            resultDiv.innerHTML = `❌ ${data.error}`;
        } else {
            const cls = data.prediction === 1 ? "fraud" : "safe";
            const icon = data.prediction === 1 ? "fa-triangle-exclamation" : "fa-circle-check";

            resultDiv.innerHTML = `
                <h2 class="${cls}">
                    <i class="fas ${icon}"></i> ${data.message}
                </h2>
                <p>Fraud Probability: ${data.fraud_probability}</p>
            `;
        }

    } catch {
        spinner.classList.add("hidden");
        resultDiv.innerHTML = "❌ Error connecting to server";
    }
});

/* 🌗 Dark Mode Toggle */
toggle.addEventListener("click", () => {
    document.body.classList.toggle("dark");
    document.body.classList.toggle("light");

    toggle.innerHTML = document.body.classList.contains("dark")
        ? '<i class="fas fa-sun"></i>'
        : '<i class="fas fa-moon"></i>';
});
