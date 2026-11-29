"""Evaluate Qwen2.5-1.5B and Granite-3.1-2B on the CounterFact setup."""

import reproduce_platos_key as benchmark

MODELS = {
    "qwen15": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "granite2": ("ibm-granite/granite-3.1-2b-base", "bcf4e33e7debde263041db41869f9cdbeaae3f01"),
}
benchmark.MODELS.update(MODELS)


class StudyModel(benchmark.Model):
    # Use less padding for these two larger checkpoints.
    length_bucket_screening = True

    def logits(self, hidden):
        logits = super().logits(hidden)
        if self.key == "granite2":
            logits = logits / self.model.config.logits_scaling
        return logits


if __name__ == "__main__":
    benchmark.main(
        model_specs=MODELS, model_class=StudyModel, default_output="outputs/results_cheng_smallest.json",
        reserved_subjects=("france", "germany"), diagnostics=True,
    )
