document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("predict-form");
    const predictionCard = document.getElementById("prediction-card");
    const predResult = document.getElementById("pred-result");
    const predProb = document.getElementById("pred-prob");
    const predBar = document.getElementById("pred-bar");
    const submitBtn = document.getElementById("submit-btn");

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        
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
            age: parseInt(formData.get("age")),
            female: parseInt(formData.get("female")),
            educ: parseInt(formData.get("educ")),
            inc_q: parseInt(formData.get("inc_q")),
            emp_in: parseInt(formData.get("emp_in")),
            urbanicity: parseInt(formData.get("urbanicity")),
            internet_use: parseInt(formData.get("internet_use")),
            regionwb: formData.get("regionwb")
        };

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
                
                // Display Card
                predictionCard.classList.remove("hidden");
                predictionCard.scrollIntoView({ behavior: 'smooth', block: 'start' });

                // Animate changes
                predProb.innerText = result.probability.toFixed(3);
                const percent = Math.round(result.probability * 100);
                
                // Small delay to allow layout recalculation
                setTimeout(() => {
                    predBar.style.width = percent + "%";
                    
                    if (result.prediction === 1) {
                        predResult.innerText = "Likely to have account";
                        predResult.classList.remove("text-slate-500");
                        predResult.classList.add("text-[#003049]");
                    } else {
                        predResult.innerText = "Unlikely to have account";
                        predResult.classList.remove("text-[#003049]");
                        predResult.classList.add("text-slate-500");
                    }
                }, 50);

            } else {
                // console.error("Backend error");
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
