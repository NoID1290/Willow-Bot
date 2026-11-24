package local.minecraft.ai;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

/**
 * Coordinates opt-in, sleep-phase local fine-tuning via brain/finetune/cli.py.
 * Never launches GPU training while Willow's gameplay brain or Ollama models are loaded.
 */
final class FineTuneManager {
    private volatile Process activeJob;
    private volatile String activeSummary = "";

    boolean isRunning() {
        Process p = activeJob;
        return p != null && p.isAlive();
    }

    String activeSummary() {
        return isRunning() ? activeSummary : "";
    }

    static String readPromotedModel(Path worldDir) {
        if (worldDir == null) return "";
        Path file = worldDir.resolve("finetune/active-model.txt");
        if (!Files.isRegularFile(file)) return "";
        try {
            String name = Files.readString(file, StandardCharsets.UTF_8).trim();
            return OllamaModels.validName(name) ? name : "";
        } catch (IOException e) {
            return "";
        }
    }

    CompletableFuture<String> status(Path runtimeDir, Path worldDir, int minDataset) {
        return CompletableFuture.supplyAsync(() -> {
            if (isRunning()) {
                return "Sleep-phase fine-tuning is running: " + activeSummary + " (see Konsole / world/localai/finetune/status.json)";
            }
            try {
                BrainBridge.extractScripts(runtimeDir);
                JsonObject json = runJsonCommand(List.of(
                        BrainBridge.getPythonBinary(),
                        runtimeDir.resolve("finetune/cli.py").toString(),
                        "status",
                        "--world-dir", worldDir.toString(),
                        "--min-dataset", String.valueOf(Math.max(1, minDataset))
                ), 20);
                JsonObject ds = json.has("dataset") && json.get("dataset").isJsonObject()
                        ? json.getAsJsonObject("dataset") : new JsonObject();
                int accepted = ds.has("accepted_sft") ? ds.get("accepted_sft").getAsInt() : 0;
                int dpo = ds.has("dpo_pairs") ? ds.get("dpo_pairs").getAsInt() : 0;
                int req = ds.has("min_dataset_size") ? ds.get("min_dataset_size").getAsInt() : minDataset;
                String active = json.has("active_model") ? json.get("active_model").getAsString() : "";
                int versions = json.has("versions_count") ? json.get("versions_count").getAsInt() : 0;
                double diskMb = json.has("disk_mb") ? json.get("disk_mb").getAsDouble() : 0.0;
                String unsloth = json.has("unsloth_bin") ? json.get("unsloth_bin").getAsString() : "";
                String lastState = "idle";
                if (json.has("last_run") && json.get("last_run").isJsonObject()) {
                    var lr = json.getAsJsonObject("last_run");
                    if (lr.has("state")) lastState = lr.get("state").getAsString();
                }
                return String.format(
                        "Fine-tune [%s]: verified=%d/%d SFT (%d DPO), active=%s, versions=%d, disk=%.1fMB, unsloth=%s",
                        lastState, accepted, req, dpo,
                        active.isEmpty() ? "(base)" : active,
                        versions, diskMb,
                        unsloth.isEmpty() ? "missing" : "ready"
                );
            } catch (Exception e) {
                return "Fine-tune status error: " + LocalAiMod.rootMessage(e);
            }
        });
    }

    CompletableFuture<JsonObject> startSleepTraining(
            Path runtimeDir,
            Path worldDir,
            String currentModel,
            String baseModel,
            int minDataset,
            int maxDiskMb,
            boolean dpo,
            boolean detached
    ) {
        return CompletableFuture.supplyAsync(() -> {
            synchronized (this) {
                if (isRunning()) {
                    throw new IllegalStateException("Fine-tuning is already running");
                }
            }
            try {
                BrainBridge.extractScripts(runtimeDir);
                Files.createDirectories(worldDir.resolve("finetune"));
                // Ensure Ollama releases all GPU VRAM before launching Unsloth.
                OllamaService.get().unloadAll(currentModel);

                var cmd = new ArrayList<String>(List.of(
                        BrainBridge.getPythonBinary(),
                        runtimeDir.resolve("finetune/cli.py").toString(),
                        "train",
                        "--world-dir", worldDir.toString(),
                        "--current-model", currentModel,
                        "--min-dataset", String.valueOf(Math.max(1, minDataset)),
                        "--max-disk-mb", String.valueOf(Math.max(512, maxDiskMb))
                ));
                if (baseModel != null && !baseModel.isBlank()) {
                    cmd.add("--base-model");
                    cmd.add(baseModel.trim());
                }
                if (dpo) {
                    cmd.add("--dpo");
                }

                ProcessBuilder pb = new ProcessBuilder(cmd);
                pb.redirectErrorStream(true);
                Path jobLog = worldDir.resolve("finetune/job.log");
                if (detached) {
                    pb.redirectOutput(ProcessBuilder.Redirect.appendTo(jobLog.toFile()));
                    Process proc = pb.start();
                    activeJob = proc;
                    activeSummary = "detached sleep-phase training (" + currentModel + ")";
                    JsonObject out = new JsonObject();
                    out.addProperty("ok", true);
                    out.addProperty("state", "started_detached");
                    return out;
                }

                activeSummary = "sleep-phase training (" + currentModel + ")";
                Process proc = pb.start();
                activeJob = proc;
                String output;
                try {
                    output = new String(proc.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
                    proc.waitFor(2, TimeUnit.HOURS);
                } finally {
                    activeJob = null;
                    activeSummary = "";
                }
                Files.writeString(jobLog, output, StandardCharsets.UTF_8);
                return parseLastJsonObject(output);
            } catch (Exception e) {
                activeJob = null;
                activeSummary = "";
                JsonObject err = new JsonObject();
                err.addProperty("ok", false);
                err.addProperty("state", "failed");
                err.addProperty("error", LocalAiMod.rootMessage(e));
                return err;
            }
        });
    }

    CompletableFuture<JsonObject> rollback(Path runtimeDir, Path worldDir) {
        return CompletableFuture.supplyAsync(() -> {
            if (isRunning()) {
                JsonObject err = new JsonObject();
                err.addProperty("ok", false);
                err.addProperty("message", "Cannot roll back while fine-tuning is running.");
                return err;
            }
            try {
                BrainBridge.extractScripts(runtimeDir);
                return runJsonCommand(List.of(
                        BrainBridge.getPythonBinary(),
                        runtimeDir.resolve("finetune/cli.py").toString(),
                        "rollback",
                        "--world-dir", worldDir.toString()
                ), 20);
            } catch (Exception e) {
                JsonObject err = new JsonObject();
                err.addProperty("ok", false);
                err.addProperty("message", "Rollback failed: " + LocalAiMod.rootMessage(e));
                return err;
            }
        });
    }

    private static JsonObject runJsonCommand(List<String> cmd, int timeoutSeconds) throws IOException, InterruptedException {
        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        Process p = pb.start();
        String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        if (!p.waitFor(timeoutSeconds, TimeUnit.SECONDS)) {
            p.destroyForcibly();
            throw new IOException("Fine-tune CLI timed out after " + timeoutSeconds + "s");
        }
        return parseLastJsonObject(out);
    }

    private static JsonObject parseLastJsonObject(String text) throws IOException {
        if (text == null) throw new IOException("Empty output from fine-tune CLI");
        int start = text.indexOf('{');
        int end = text.lastIndexOf('}');
        if (start < 0 || end <= start) {
            throw new IOException("Unexpected fine-tune CLI output: " + text.trim());
        }
        return JsonParser.parseString(text.substring(start, end + 1)).getAsJsonObject();
    }
}
