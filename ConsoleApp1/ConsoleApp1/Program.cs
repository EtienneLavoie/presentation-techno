using ConsoleApp1;

// Commente ou décommente la ligne souhaitée pour tester l'un ou l'autre :
// await TestMotsAsync();
await TestImagesAsync();

// =========================================================================
// TEST 1 : Comparaison de mots
// =========================================================================
static async Task TestMotsAsync()
{
    using var service = new OllamaEmbeddingService(model: "qwen3-embedding:4b");

    var refWord = "Chien";
    string[] candidates = ["chien", "chein", "chat", "voiture", "Chien", "arabe"];

    // 1. Vecteur unique (2 560 dimensions)
    float[] queryVec = await service.EmbedAsync(refWord);
    Console.WriteLine($"Dimensions du vecteur : {queryVec.Length}");

    // 2. Comparaison sémantique en lot
    float[][] candidateVecs = await service.EmbedBatchAsync(candidates);

    Console.WriteLine("Phrase de référence: " + refWord);

    for (int i = 0; i < candidates.Length; i++)
    {
        float score = OllamaEmbeddingService.CosineSimilarity(queryVec, candidateVecs[i]);
        Console.WriteLine($"Score {score:F4} -> {candidates[i]}");
    }
}

// =========================================================================
// TEST 2 : Comparaison d'images via embeddings
// =========================================================================
static async Task TestImagesAsync()
{
    using var embeddingService = new OllamaEmbeddingService(model: "qwen3-embedding:4b");
    using var visionService = new OllamaVisionService(model: "qwen3-vl:2b");

    string projectRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, @"..\..\.."));
    string imgFolder = Path.Combine(projectRoot, "img");

    var refImage = Path.Combine(imgFolder, "img1.jpg");
    string[] imageCandidates =
    [
        Path.Combine(imgFolder, "img2.jpg"),
        Path.Combine(imgFolder, "img3.jpg")
    ];

    // 1. Description de l'image de référence -> vecteur d'embedding
    string refDescription = await visionService.DescribeImageAsync(refImage);
    float[] queryVec = await embeddingService.EmbedAsync(refDescription);
    Console.WriteLine($"Dimensions du vecteur (image) : {queryVec.Length}");

    // 2. Descriptions en lot -> vecteurs d'embeddings -> comparaison cosinus
    string[] descriptions = await visionService.DescribeBatchAsync(imageCandidates, maxConcurrency: 1);
    float[][] candidateVecs = await embeddingService.EmbedBatchAsync(descriptions);

    Console.WriteLine($"Image de référence: {refImage} ({refDescription})");

    for (int i = 0; i < imageCandidates.Length; i++)
    {
        float score = OllamaEmbeddingService.CosineSimilarity(queryVec, candidateVecs[i]);
        Console.WriteLine($"Score {score:F4} -> {imageCandidates[i]} [{descriptions[i]}]");
    }
}