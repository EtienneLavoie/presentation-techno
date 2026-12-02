using ConsoleApp1;

// Commente ou décommente la ligne souhaitée pour tester l'un ou l'autre :
await TestMotsAsync();
//await TestImagesAsync();

// =========================================================================
// TEST 1 : Comparaison de mots
// =========================================================================
static async Task TestMotsAsync()
{
    using var service = new OllamaEmbeddingService(model: "qwen3-embedding:4b");

    var refWord = "Chien";
    string[] candidates = ["chien", "chein", "chat", "voiture", "Chien", "Golden Retriever"];

    //var refWord = "Souris";
    //string[] candidates = ["sourire", "Clavier", "Rat", "Trackpad", "Fromage", "Souris sans fil"];
    
    //var refWord = "Quel est le meilleur PC ?";
    //string[] candidates = ["Quel est le pire PC ?", "Quelle est la meilleure console de jeux ?", "Comment réparer un écran d'ordinateur cassé ?", "Quel est le meilleur film de science-fiction ?", "Configuration idéale pour un ordinateur gamer."];
    

    
    

    // 1. Vecteur unique (2 560 dimensions)
    float[] queryVec = await service.EmbedAsync(refWord);
    Console.WriteLine($"Dimensions du vecteur : {queryVec.Length}");

    // 2. Comparaison sémantique en lot
    float[][] candidateVecs = await service.EmbedBatchAsync(candidates);

    Console.WriteLine("Phrase de référence: " + refWord);

    var resultats = new List<(string Mot, float Score)>();

    for (int i = 0; i < candidates.Length; i++)
    {
        float score = OllamaEmbeddingService.CosineSimilarity(queryVec, candidateVecs[i]);
        resultats.Add((candidates[i], score));
        Console.WriteLine($"Score {score:F4} -> {candidates[i]}");
    }

    AfficherOrdreResultats(resultats);
}

static void AfficherOrdreResultats(List<(string Mot, float Score)> resultats)
{
    var classes = resultats
        .OrderByDescending(r => r.Score)
        .ToList();

    Console.WriteLine();
    Console.WriteLine("=== Ordre du plus proche au moins proche ===");
    for (int i = 0; i < classes.Count; i++)
    {
        Console.WriteLine($"{i + 1}. {classes[i].Mot} ({classes[i].Score:F4})");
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