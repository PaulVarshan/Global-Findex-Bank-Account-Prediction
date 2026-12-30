document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("predict-form");
    const predictionCard = document.getElementById("prediction-card");
    const resultsContainer = document.getElementById("results-container");
    const insightText = document.getElementById("insight-text");
    const submitBtn = document.getElementById("submit-btn");

    const modelSelect = document.getElementById("model-select");
    const modelInfo = document.getElementById("model-info");
    const formContainer = document.getElementById("form-container");
    const fieldGroups = document.querySelectorAll(".field-group");

    // Verified metrics from held-out test evaluations (see reports/model_results.md)
    const modelDetails = {
        v1: {
            title: "Version 1 — Baseline (Demographic + Region)",
            purpose: "Establishes the initial baseline using 8 demographic and socioeconomic features including World Bank region (regionwb).",
            algorithms: ["Logistic Regression (Balanced)", "Random Forest (Balanced)"],
            metrics: [
                "Logistic Regression: 73.21% Acc | 78.1% Unbanked Recall | 0.821 AUC",
                "Random Forest: 73.42% Acc | 59.3% Unbanked Recall | 0.763 AUC"
            ],
            features: ["Age", "Gender", "Education", "Income Quintile", "Workforce Status", "Internet Access", "Urbanicity", "Region (regionwb)"]
        },
        v2: {
            title: "Version 2 — No Region (Ablation Study)",
            purpose: "Removes regionwb to measure how much V1 relied on regional proxies rather than individual socioeconomic traits.",
            algorithms: ["Logistic Regression (Balanced)", "Random Forest (Balanced)"],
            metrics: [
                "Logistic Regression: 71.05% Acc | 71.4% Unbanked Recall | 0.781 AUC",
                "Random Forest: 71.34% Acc | 63.7% Unbanked Recall | 0.743 AUC"
            ],
            features: ["Age", "Gender", "Education", "Income Quintile", "Workforce Status", "Internet Access", "Urbanicity"]
        },
        v3: {
            title: "Version 3 — Behavioral (Recommended Final Model)",
            purpose: "Eliminates regional shortcuts and adds behavioral indicators (mobile phone ownership, saving, and borrowing) for stronger interpretability and unbanked F1.",
            algorithms: ["Logistic Regression (Balanced)"],
            metrics: [
                "Logistic Regression: 71.28% Acc | 70.4% Unbanked Recall | 0.637 Unbanked F1 | 0.780 AUC"
            ],
            features: ["Age", "Gender", "Education", "Income Quintile", "Workforce Status", "Internet Access", "Mobile Phone", "Saved Money", "Borrowed Money"]
        }
    };

    modelSelect.addEventListener("change", (e) => {
        const selectedModel = e.target.value;
        if (!selectedModel || !modelDetails[selectedModel]) return;

        const details = modelDetails[selectedModel];
        document.getElementById("info-title").innerText = details.title;
        document.getElementById("info-purpose").innerText = details.purpose;

        document.getElementById("info-algorithms").innerHTML = details.algorithms
            .map(alg => `<li><span class="text-emerald-600 mr-2 font-bold">✓</span>${alg}</li>`).join("");

        document.getElementById("info-metrics").innerHTML = details.metrics
            .map(m => `<li class="bg-slate-50 px-2.5 py-1 rounded-lg border border-slate-100">${m}</li>`).join("");

        document.getElementById("info-features").innerHTML = details.features
            .map(f => `<li><span class="text-slate-400 mr-2">•</span>${f}</li>`).join("");

        modelInfo.classList.remove("hidden");
        formContainer.classList.remove("hidden");
        predictionCard.classList.add("hidden");

        fieldGroups.forEach(group => {
            const applicableModels = group.getAttribute("data-fields").split(",");
            const inputs = group.querySelectorAll("input, select");
            if (applicableModels.includes(selectedModel)) {
                group.classList.remove("hidden");
                inputs.forEach(input => input.disabled = false);
            } else {
                group.classList.add("hidden");
                inputs.forEach(input => input.disabled = true);
            }
        });
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();

        const selectedModel = modelSelect.value;
        if (!selectedModel) {
            alert("Please select a model version first.");
            return;
        }

        const originalHTML = submitBtn.innerHTML;
        submitBtn.innerHTML = `
            <svg class="animate-spin -ml-1 mr-2 h-4 w-4 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
            </svg>
            Calculating...
        `;
        submitBtn.disabled = true;

        const formData = new FormData(form);
        const data = { model_version: selectedModel };

        for (const [key, value] of formData.entries()) {
            data[key] = key === "regionwb" ? value : parseInt(value, 10);
        }

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(data)
            });

            const payload = await response.json();
            if (response.ok) {
                resultsContainer.innerHTML = "";
                let hasPositive = false;

                Object.entries(payload.results).forEach(([algName, algResult]) => {
                    const percent = Math.round(algResult.probability * 100);
                    const isLikely = algResult.prediction === 1;
                    if (isLikely) hasPositive = true;

                    const resultText = algResult.label || (isLikely ? "Likely to have account" : "Unlikely to have account");
                    const resultColor = isLikely ? "text-[#003049]" : "text-slate-500";

                    resultsContainer.innerHTML += `
                        <div class="mb-4">
                            <div class="flex justify-between items-end mb-1">
                                <h4 class="text-sm font-bold text-slate-700">${algName}</h4>
                                <span class="bg-[#e9f2fb] text-[#005fb8] text-[0.7rem] font-bold px-2 py-0.5 rounded">${(algResult.probability * 100).toFixed(1)}% probability</span>
                            </div>
                            <h3 class="text-base font-bold ${resultColor} mb-2 relative z-10 transition-colors">
                                ${resultText}
                            </h3>
                            <div class="h-2 w-full bg-slate-100 rounded-full overflow-hidden relative z-10">
                                <div class="h-full bg-[#003049] rounded-full transition-all duration-700 ease-out" style="width: 0%" data-target-width="${percent}%"></div>
                            </div>
                        </div>
                    `;
                });

                insightText.innerText = hasPositive
                    ? "Insight: The model estimates favorable socioeconomic and/or behavioral indicators associated with financial account ownership."
                    : "Insight: The model estimates a higher likelihood of being unbanked — key drivers in Global Findex include education, mobile/internet access, and saving activity.";

                predictionCard.classList.remove("hidden");
                predictionCard.scrollIntoView({ behavior: "smooth", block: "start" });

                setTimeout(() => {
                    resultsContainer.querySelectorAll("[data-target-width]").forEach(bar => {
                        bar.style.width = bar.getAttribute("data-target-width");
                    });
                }, 50);
            } else {
                alert((payload.error || ["Prediction failed."]).join("\n"));
            }
        } catch (error) {
            console.error("Error calculating prediction:", error);
            alert("An unexpected error occurred. Please check that the Flask server is running.");
        } finally {
            submitBtn.innerHTML = originalHTML;
            submitBtn.disabled = false;
        }
    });

    // Pre-select the recommended V3 Behavioral model on initial load for immediate usability
    modelSelect.value = "v3";
    modelSelect.dispatchEvent(new Event("change"));
});
