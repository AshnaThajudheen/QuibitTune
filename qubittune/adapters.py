"""Adapters: they let one search engine tune very different models.

Every adapter has evaluate(config, epochs) for the search and
final(config, epochs, path) for the winner.
"""
from .workloads import WORKLOADS, metric_for


class NetworkAdapter:
    """Images and tables: MLP, CNN, LSTM, ResNet."""

    def __init__(self, workload, seed, train_samples, val_samples):
        from .data import load_workload
        self.dataset, self.kind = WORKLOADS[workload]
        self.metric, self.seed = metric_for(workload), seed
        self.data = load_workload(self.dataset, self.kind, train_samples, val_samples, seed)

    def evaluate(self, config, epochs):
        from .trainer import free_gpu, train
        try:
            _, score, history = train(self.kind, config, self.data, epochs, self.seed, self.metric)
            return {"score": score, "history": history}
        finally:
            free_gpu()

    def final(self, config, epochs, path):
        from .data import load_workload
        from .trainer import free_gpu, test_and_save, train
        data = load_workload(self.dataset, self.kind, 0, 0, self.seed, final=True)
        try:
            model, score, history = train(self.kind, config, data, epochs, self.seed, self.metric)
            result = test_and_save(model, self.kind, config, data, path)
        finally:
            free_gpu()
        return {**result, "final_history": history, "final_validation": score}


class GraphAdapter:
    """ConceptNet link prediction."""
    metric = "MRR"

    def __init__(self, seed):
        from .conceptnet import ConceptNet
        self.graph, self.seed = ConceptNet(), seed

    def evaluate(self, config, epochs):
        return self.graph.evaluate(config, epochs, self.seed)

    def final(self, config, epochs, path):
        return self.graph.test(config, epochs, self.seed, path.with_suffix(".pt"))


def make_adapter(workload, seed, train_samples, val_samples):
    if WORKLOADS[workload][1] == "kg":
        return GraphAdapter(seed)
    return NetworkAdapter(workload, seed, train_samples, val_samples)
