namespace ConsoleApp1;
using System.Net.Http.Json;
using System.Text.Json.Serialization;


public sealed class OllamaEmbeddingService : IDisposable
{
    private readonly HttpClient _httpClient;
    private readonly bool _ownsHttpClient;
    private readonly string _model;

    public OllamaEmbeddingService(
        string model = "qwen3-embedding:4b",
        string baseUrl = "http://localhost:11434",
        HttpClient? httpClient = null,
        TimeSpan? timeout = null)
    {
        _model = model;
        _ownsHttpClient = httpClient is null;
        _httpClient = httpClient ?? new HttpClient
        {
            BaseAddress = new Uri(baseUrl.TrimEnd('/') + "/"),
            Timeout = timeout ?? TimeSpan.FromSeconds(60)
        };
    }

    public async Task<float[]> EmbedAsync(string text, CancellationToken cancellationToken = default)
    {
        float[][] vectors = await EmbedBatchAsync([text], cancellationToken);
        return vectors[0];
    }

    public async Task<float[][]> EmbedBatchAsync(
        IEnumerable<string> texts,
        CancellationToken cancellationToken = default)
    {
        string[] inputList = texts.ToArray();
        if (inputList.Length == 0)
        {
            return [];
        }

        var payload = new OllamaEmbedRequest(_model, inputList);
        using HttpResponseMessage response = await _httpClient.PostAsJsonAsync(
            "api/embed",
            payload,
            cancellationToken);

        response.EnsureSuccessStatusCode();

        OllamaEmbedResponse? result = await response.Content.ReadFromJsonAsync<OllamaEmbedResponse>(
            cancellationToken);

        return result?.Embeddings ?? [];
    }

    public static float CosineSimilarity(ReadOnlySpan<float> vecA, ReadOnlySpan<float> vecB)
    {
        if (vecA.Length != vecB.Length || vecA.Length == 0)
        {
            return 0f;
        }

        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;

        for (int i = 0; i < vecA.Length; i++)
        {
            double a = vecA[i];
            double b = vecB[i];
            dot += a * b;
            normA += a * a;
            normB += b * b;
        }

        if (normA == 0.0 || normB == 0.0)
        {
            return 0f;
        }

        return (float)(dot / (Math.Sqrt(normA) * Math.Sqrt(normB)));
    }

    public void Dispose()
    {
        if (_ownsHttpClient)
        {
            _httpClient.Dispose();
        }
    }

    private sealed record OllamaEmbedRequest(
        [property: JsonPropertyName("model")] string Model,
        [property: JsonPropertyName("input")] string[] Input);

    private sealed record OllamaEmbedResponse(
        [property: JsonPropertyName("embeddings")] float[][] Embeddings);
}