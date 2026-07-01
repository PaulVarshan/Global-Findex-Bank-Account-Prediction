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

    const modelDetails = {
        v1: {
            title: "Model Version 1 - Baseline",
            purpose: "The first version of the project. Uses demographic and socioeconomic features to establish a baseline.",
            algorithms: ["Logistic Regression", "Random Forest"],
            accuracy: ["Logistic Regression : 73.21%", "Random Forest : 73.42%"],
            features: ["Age", "Gender", "Education", "Income", "Employment", "Internet", "Region", "Urbanicity"]
        },
        v2: {
            title: "Model Version 2 - No Region",
            purpose: "Aims to see if the model generalizes better without relying on specific regional geographic features.",
            algorithms: ["Logistic Regression", "Random Forest"],
            accuracy: ["Logistic Regression : 72.80%", "Random Forest : 72.95%"],
            features: ["Age", "Gender", "Education", "Income", "Employment", "Internet", "Urbanicity"]
        },
        v3: {
            title: "Model Version 3 - Behavioral",
            purpose: "Focuses on behavioral indicators like saving and borrowing habits, dropping less impactful demographics.",
            algorithms: ["Logistic Regression"],
            accuracy: ["Logistic Regression : 78.50%"],
            features: ["Age", "Gender", "Education", "Income", "Employment", "Internet", "Mobile Phone", "Saved Money", "Borrowed Money"]
        }
    };

    modelSelect.addEventListener("change", (e) => {
        const selectedModel = e.target.value;
        if (!selectedModel || !modelDetails[selectedModel]) return;

        // Update Model Info Section
        const details = modelDetails[selectedModel];
        document.getElementById("info-title").innerText = details.title;
        document.getElementById("info-purpose").innerText = details.purpose;
        
        document.getElementById("info-algorithms").innerHTML = details.algorithms
            .map(alg => `<li><span class="text-green-500 mr-2">✓</span>${alg}</li>`).join("");
            
        document.getElementById("info-accuracy").innerHTML = details.accuracy
            .map(acc => `<li>${acc}</li>`).join("");
            
        document.getElementById("info-features").innerHTML = details.features
            .map(f => `<li><span class="text-slate-400 mr-2">•</span>${f}</li>`).join("");

        modelInfo.classList.remove("hidden");
        formContainer.classList.remove("hidden");
        predictionCard.classList.add("hidden");

        // Toggle form fields
        fieldGroups.forEach(group => {
            const applicableModels = group.getAttribute("data-fields").split(",");
            if (applicableModels.includes(selectedModel)) {
                group.classList.remove("hidden");
                // enable inputs
                const inputs = group.querySelectorAll("input, select");
                inputs.forEach(input => input.disabled = false);
            } else {
                group.classList.add("hidden");
                // disable inputs so they aren't validated or submitted
                const inputs = group.querySelectorAll("input, select");
                inputs.forEach(input => input.disabled = true);
            }
        });
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const selectedModel = modelSelect.value;
        if (!selectedModel) {
            alert("Please select a model first.");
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
        const data = {
            model_version: selectedModel
        };
        
        // Only collect active fields
        for (let [key, value] of formData.entries()) {
            if (key !== "regionwb") {
                data[key] = parseInt(value);
            } else {
                data[key] = value;
            }
        }

        try {
            const response = await fetch("/", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(data)
            });
            
            if (response.ok) {
                const result = await response.json();
                
                resultsContainer.innerHTML = "";
                
                let hasPositive = false;
                
                Object.entries(result.results).forEach(([algName, algResult]) => {
                    const percent = Math.round(algResult.probability * 100);
                    const isLikely = algResult.prediction === 1;
                    if (isLikely) hasPositive = true;
                    
                    const resultText = isLikely ? "Likely to have account" : "Unlikely to have account";
                    const resultColor = isLikely ? "text-[#003049]" : "text-slate-500";
                    
                    const resultHtml = `
                        <div class="mb-4">
                            <div class="flex justify-between items-end mb-1">
                                <h4 class="text-sm font-bold text-slate-700">${algName}</h4>
                                <span class="bg-[#e9f2fb] text-[#005fb8] text-[0.7rem] font-bold px-2 py-0.5 rounded">${algResult.probability.toFixed(3)}</span>
                            </div>
                            <h3 class="text-base font-bold ${resultColor} mb-2 relative z-10 transition-colors">
                                ${resultText}
                            </h3>
                            <div class="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden relative z-10">
                                <div class="h-full bg-[#003049] rounded-full transition-all duration-700 ease-out" style="width: 0%" data-target-width="${percent}%"></div>
                            </div>
                        </div>
                    `;
                    resultsContainer.innerHTML += resultHtml;
                });
                
                if (hasPositive) {
                    insightText.innerText = "Insight: The model predicts favorable conditions for owning a bank account based on the provided profile.";
                } else {
                    insightText.innerText = "Insight: The model suggests a lower probability of owning a bank account. Consider improving financial indicators.";
                }
                
                // Display Card
                predictionCard.classList.remove("hidden");
                predictionCard.scrollIntoView({ behavior: 'smooth', block: 'start' });

                // Animate bars after a short delay
                setTimeout(() => {
                    const bars = resultsContainer.querySelectorAll('[data-target-width]');
                    bars.forEach(bar => {
                        bar.style.width = bar.getAttribute('data-target-width');
                    });
                }, 50);

            } else {
                const err = await response.json();
                alert(err.error.join("\n"));
            }
        } catch (error) {
            console.error("Error calculating prediction:", error);
            alert("An error occurred. Please try again.");
        } finally {
            submitBtn.innerHTML = originalHTML;
            submitBtn.disabled = false;
        }
    });
});
