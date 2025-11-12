using System;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace UTS_ML
{
    public class BeritaInput
    {
        [LoadColumn(0)]
        public string Text { get; set; }

        [LoadColumn(1)]
        public bool Label { get; set; }
    }

    public class BeritaPrediction
    {
        [ColumnName("PredictedLabel")]
        public bool PredictedLabel { get; set; }
        public float Score { get; set; }
    }

    class Program
    {
        static void Main(string[] args)
        {
            var context = new MLContext();

            // Contoh data latih manual
            var data = new[]
            {
                new BeritaInput { Text = "Pemerintah membagikan bantuan sosial kepada warga", Label = false },
                new BeritaInput { Text = "Artis terkenal meninggal akibat vaksin Covid-19", Label = true },
                new BeritaInput { Text = "Banjir besar melanda Tasikmalaya", Label = false },
                new BeritaInput { Text = "Minum air rebusan daun bisa sembuhkan kanker", Label = true }
            };

            // Load data ke ML.NET
            var trainData = context.Data.LoadFromEnumerable(data);

            // Pipeline training
            var pipeline = context.Transforms.Text.FeaturizeText("Features", nameof(BeritaInput.Text))
                .Append(context.BinaryClassification.Trainers.SdcaLogisticRegression(labelColumnName: "Label", featureColumnName: "Features"));

            // Latih model
            var model = pipeline.Fit(trainData);

            // Prediksi contoh berita baru
            var predEngine = context.Model.CreatePredictionEngine<BeritaInput, BeritaPrediction>(model);

            var input = new BeritaInput { Text = "Vaksin menyebabkan penyakit baru" };
            var prediction = predEngine.Predict(input);

            Console.WriteLine($"Berita: {input.Text}");
            Console.WriteLine($"Prediksi Hoax: {prediction.PredictedLabel}");
        }
    }
}
