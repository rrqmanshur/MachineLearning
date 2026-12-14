const { createApp, reactive, ref, computed, onMounted } = Vue;

const defaults = () => ({
  gender: "Female", SeniorCitizen: "No", Partner: "No", Dependents: "No",
  tenure: 12, PhoneService: "Yes", MultipleLines: "No",
  InternetService: "Fiber optic", OnlineSecurity: "No", OnlineBackup: "No",
  DeviceProtection: "No", TechSupport: "No", StreamingTV: "No", StreamingMovies: "No",
  Contract: "Month-to-month", PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check", MonthlyCharges: 70.35,
});

const presets = {
  risky: { ...defaults(), tenure: 2, MonthlyCharges: 85.5, InternetService: "Fiber optic",
           Contract: "Month-to-month", PaymentMethod: "Electronic check" },
  loyal: { ...defaults(), tenure: 60, MonthlyCharges: 45.2, InternetService: "DSL",
           Contract: "Two year", PaymentMethod: "Bank transfer (automatic)", Partner: "Yes",
           Dependents: "Yes", OnlineSecurity: "Yes", TechSupport: "Yes", PaperlessBilling: "No" },
};

createApp({
  setup() {
    const form = reactive(defaults());
    const totalCharges = ref(null);
    const result = ref(null);
    const info = ref(null);
    const loading = ref(false);
    const error = ref("");

    const opt = {
      Contract: ["Month-to-month", "One year", "Two year"],
      PaymentMethod: ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
      InternetService: ["DSL", "Fiber optic", "No"],
      phone: ["Yes", "No", "No phone service"],
      net: ["Yes", "No", "No internet service"],
    };
    const addons = [
      { key: "OnlineSecurity", label: "Online security" },
      { key: "OnlineBackup", label: "Online backup" },
      { key: "DeviceProtection", label: "Device protection" },
      { key: "TechSupport", label: "Tech support" },
      { key: "StreamingTV", label: "Streaming TV" },
      { key: "StreamingMovies", label: "Streaming movies" },
    ];

    onMounted(async () => {
      try { info.value = await (await fetch("/api/model-info")).json(); } catch (e) { /* opsional */ }
    });

    const applyPreset = (name) => {
      Object.assign(form, presets[name]);
      totalCharges.value = null;
      result.value = null;
    };

    const submit = async () => {
      loading.value = true; error.value = "";
      const payload = { ...form };
      if (totalCharges.value !== null && totalCharges.value !== "") payload.TotalCharges = totalCharges.value;
      try {
        const res = await fetch("/api/predict", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw new Error("Input tidak valid (kode " + res.status + ")");
        result.value = await res.json();
      } catch (e) {
        error.value = e.message || "Gagal menghubungi server";
      } finally { loading.value = false; }
    };

    return { form, totalCharges, result, info, loading, error, opt, addons, applyPreset, submit };
  },
}).mount("#app");
