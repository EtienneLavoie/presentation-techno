namespace ConsoleApp1;

using System.Net.Http.Json;
using System.Text.Json.Serialization;

public sealed class OllamaVisionService : IDisposable
{
    private readonly HttpClient _httpClient;
    private readonly bool _ownsHttpClient;
    private readonly string _model;

    public OllamaVisionService(
        string model = "qwen3-vl:2b",
        string baseUrl = "http://localhost:11434",
        HttpClient? httpClient = null,
        TimeSpan? timeout = null)
    {
        _model = model;
        _ownsHttpClient = httpClient is null;
        _httpClient = httpClient ?? new HttpClient
        {
            BaseAddress = new Uri(baseUrl.TrimEnd('/') + "/"),
            Timeout = timeout ?? TimeSpan.FromSeconds(120)
        };
    }

    public async Task<string> DescribeImageAsync(
        string imagePath,
        string? prompt = null,
        CancellationToken cancellationToken = default)
    {
        byte[] bytes = await File.ReadAllBytesAsync(imagePath, cancellationToken);
        string base64Image = Convert.ToBase64String(bytes);
        return await DescribeBase64ImageAsync(base64Image, prompt, cancellationToken);
    }

    public async Task<string> DescribeBase64ImageAsync(
        string base64Image,
        string? prompt = null,
        CancellationToken cancellationToken = default)
    {
        string effectivePrompt = string.IsNullOrWhiteSpace(prompt)
            ? "Décris brièvement le sujet principal et les éléments clés de cette image en une courte phrase."
            : prompt;

        var payload = new OllamaGenerateRequest(
            Model: _model,
            Prompt: effectivePrompt,
            Images: [base64Image],
            Stream: false);

        using HttpResponseMessage response = await _httpClient.PostAsJsonAsync(
            "api/generate",
            payload,
            cancellationToken);

        response.EnsureSuccessStatusCode();

        OllamaGenerateResponse? result = await response.Content.ReadFromJsonAsync<OllamaGenerateResponse>(
            cancellationToken);

        return result?.Response?.Trim() ?? string.Empty;
    }

    public async Task<string[]> DescribeBatchAsync(
        IEnumerable<string> imagePaths,
        string? prompt = null,
        int maxConcurrency = 1,
        CancellationToken cancellationToken = default)
    {
        string[] paths = imagePaths.ToArray();
        if (paths.Length == 0)
        {
            return [];
        }

        int parallelism = Math.Max(1, maxConcurrency);
        using var semaphore = new SemaphoreSlim(parallelism, parallelism);
        string[] results = new string[paths.Length];

        Task[] tasks = paths.Select(async (path, index) =>
        {
            await semaphore.WaitAsync(cancellationToken);
            try
            {
                results[index] = await DescribeImageAsync(path, prompt, cancellationToken);
            }
            finally
            {
                semaphore.Release();
            }
        }).ToArray();

        await Task.WhenAll(tasks);
        return results;
    }

    public void Dispose()
    {
        if (_ownsHttpClient)
        {
            _httpClient.Dispose();
        }
    }

    private sealed record OllamaGenerateRequest(
        [property: JsonPropertyName("model")] string Model,
        [property: JsonPropertyName("prompt")] string Prompt,
        [property: JsonPropertyName("images")] string[] Images,
        [property: JsonPropertyName("stream")] bool Stream);

    private sealed record OllamaGenerateResponse(
        [property: JsonPropertyName("response")] string? Response);
}