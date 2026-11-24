package local.minecraft.ai;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

/** User overrides for one Ollama model; null fields mean "auto-detect from the model". */
public final class ModelSettings {
    private static final Gson GSON = new Gson();
    public Integer contextLength;
    public Integer actorTokens;
    public Integer planTokens;
    public Double temperature;
    public String think;
    public String vision;
    public String rag;
    public Integer ragTopK;
    public Double ragBudgetShare;
    public String ragEmbedModel;

    public ModelSettings copy() {
        var copy = new ModelSettings();
        copy.contextLength = contextLength;
        copy.actorTokens = actorTokens;
        copy.planTokens = planTokens;
        copy.temperature = temperature;
        copy.think = think;
        copy.vision = vision;
        copy.rag = rag;
        copy.ragTopK = ragTopK;
        copy.ragBudgetShare = ragBudgetShare;
        copy.ragEmbedModel = ragEmbedModel;
        return copy;
    }

    public boolean isEmpty() {
        return contextLength == null && actorTokens == null && planTokens == null && temperature == null
                && (think == null || think.equals("auto"))
                && (vision == null || vision.equals("auto"))
                && (rag == null || rag.equals("auto"))
                && ragTopK == null && ragBudgetShare == null
                && (ragEmbedModel == null || ragEmbedModel.isBlank());
    }

    /** Mirrors brain/modelprofile.py validate_settings so bad values are refused before saving. */
    public void validate() {
        if (contextLength != null && (contextLength < 4096 || contextLength > 262144))
            throw new IllegalArgumentException("Context length must be 4096-262144");
        if (actorTokens != null && (actorTokens < 256 || actorTokens > 16384))
            throw new IllegalArgumentException("Actor output must be 256-16384 tokens");
        if (planTokens != null && (planTokens < 256 || planTokens > 16384))
            throw new IllegalArgumentException("Strategist output must be 256-16384 tokens");
        if (temperature != null && (temperature.isNaN() || temperature < 0 || temperature > 2))
            throw new IllegalArgumentException("Temperature must be 0-2");
        if (think != null && !think.equals("auto") && !think.equals("on") && !think.equals("off"))
            throw new IllegalArgumentException("Thinking must be auto, on or off");
        if (vision != null && !vision.equals("auto") && !vision.equals("on") && !vision.equals("off"))
            throw new IllegalArgumentException("Vision must be auto, on or off");
        if (rag != null && !rag.equals("auto") && !rag.equals("on") && !rag.equals("off"))
            throw new IllegalArgumentException("RAG must be auto, on or off");
        if (ragTopK != null && (ragTopK < 1 || ragTopK > 16))
            throw new IllegalArgumentException("RAG top-k must be 1-16");
        if (ragBudgetShare != null && (ragBudgetShare.isNaN() || ragBudgetShare < 0 || ragBudgetShare > 0.40))
            throw new IllegalArgumentException("RAG budget share must be 0.0-0.40");
        if (ragEmbedModel != null && !ragEmbedModel.isBlank() && !OllamaModels.validName(ragEmbedModel))
            throw new IllegalArgumentException("RAG embedding model must be a valid local Ollama model name");
    }

    public String toJson() {
        JsonObject json = GSON.toJsonTree(this).getAsJsonObject();
        if ("auto".equals(think)) json.remove("think");
        if ("auto".equals(vision)) json.remove("vision");
        if ("auto".equals(rag)) json.remove("rag");
        if (ragEmbedModel != null && ragEmbedModel.isBlank()) json.remove("ragEmbedModel");
        return json.toString();
    }
}
