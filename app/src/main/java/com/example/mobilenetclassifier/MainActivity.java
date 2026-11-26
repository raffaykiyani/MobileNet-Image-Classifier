package com.example.mobilenetclassifier;

import android.app.Activity;
import android.content.Intent;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;

import androidx.core.splashscreen.SplashScreen;
import com.google.android.material.card.MaterialCardView;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

public class MainActivity extends Activity {
    private static final int PICK_IMAGE = 42;
    private static final int INPUT_SIZE = 224;
    private static final String MODEL_FILE = "mobilenet_v2_1.0_224.tflite";

    private Interpreter interpreter;
    private ImageView ivPreview;
    private View placeholderContainer;
    private Button btnChooseImage;
    private TextView tvStatus;
    private MaterialCardView cardPredictions;
    private LinearLayout predictionsContainer;

    private final List<String> labels = new ArrayList<>();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        SplashScreen.installSplashScreen(this);
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        ivPreview = findViewById(R.id.iv_preview);
        placeholderContainer = findViewById(R.id.placeholder_container);
        btnChooseImage = findViewById(R.id.btn_choose_image);
        tvStatus = findViewById(R.id.tv_status);
        cardPredictions = findViewById(R.id.card_predictions);
        predictionsContainer = findViewById(R.id.predictions_container);

        btnChooseImage.setOnClickListener(v -> openPicker());

        loadLabels();
        loadModel();
    }

    private void loadLabels() {
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(getAssets().open("labels.txt")))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.trim().isEmpty()) {
                    labels.add(line.trim());
                }
            }
        } catch (Exception ignored) {
            // Optional fallback if labels file fails
        }
    }

    private void loadModel() {
        try {
            interpreter = new Interpreter(loadAssetModel(MODEL_FILE));
            tvStatus.setText("Model loaded ready. Choose an image to classify.");
        } catch (Exception e) {
            tvStatus.setText("Failed to load model asset: " + e.getMessage());
            btnChooseImage.setEnabled(false);
        }
    }

    private MappedByteBuffer loadAssetModel(String filename) throws IOException {
        try (AssetFileDescriptor fileDescriptor = getAssets().openFd(filename);
             FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
             FileChannel fileChannel = inputStream.getChannel()) {
            long startOffset = fileDescriptor.getStartOffset();
            long declaredLength = fileDescriptor.getDeclaredLength();
            return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
        }
    }

    private void openPicker() {
        Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
        intent.setType("image/*");
        startActivityForResult(intent, PICK_IMAGE);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != PICK_IMAGE || resultCode != RESULT_OK || data == null) return;
        Uri uri = data.getData();
        if (uri == null) return;

        try {
            Bitmap bitmap = BitmapFactory.decodeStream(getContentResolver().openInputStream(uri));
            if (bitmap == null) {
                tvStatus.setText("Unable to decode the selected image.");
                return;
            }

            placeholderContainer.setVisibility(View.GONE);
            ivPreview.setVisibility(View.VISIBLE);
            ivPreview.setImageBitmap(bitmap);

            classify(bitmap);
        } catch (Exception e) {
            tvStatus.setText("Error reading image: " + e.getMessage());
        }
    }

    private ByteBuffer makeInput(Bitmap bitmap) {
        Bitmap resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true);
        ByteBuffer input = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3);
        input.order(ByteOrder.nativeOrder());
        int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);
        for (int p : pixels) {
            input.putFloat((((p >> 16) & 0xff) - 127.5f) / 127.5f); // red
            input.putFloat((((p >> 8) & 0xff) - 127.5f) / 127.5f);  // green
            input.putFloat(((p & 0xff) - 127.5f) / 127.5f);        // blue
        }
        input.rewind();
        return input;
    }

    private void classify(Bitmap bitmap) {
        if (interpreter == null) return;
        try {
            ByteBuffer input = makeInput(bitmap);
            float[][] output = new float[1][1001];
            interpreter.run(input, output);

            int[] top = topIndices(output[0], 5);
            displayPredictions(top, output[0]);
            tvStatus.setText("Inference completed.");
        } catch (Exception e) {
            tvStatus.setText("Inference error: " + e.getMessage());
        }
    }

    private void displayPredictions(int[] indices, float[] scores) {
        predictionsContainer.removeAllViews();
        cardPredictions.setVisibility(View.VISIBLE);
        LayoutInflater inflater = LayoutInflater.from(this);

        for (int i = 0; i < indices.length; i++) {
            int classIndex = indices[i];
            float confidence = scores[classIndex];
            int percentage = Math.round(confidence * 100);

            String labelName = getLabelName(classIndex);

            View itemView = inflater.inflate(R.layout.item_prediction, predictionsContainer, false);
            TextView tvRank = itemView.findViewById(R.id.tv_rank);
            TextView tvLabel = itemView.findViewById(R.id.tv_label);
            TextView tvConfidence = itemView.findViewById(R.id.tv_confidence);
            ProgressBar progressConfidence = itemView.findViewById(R.id.progress_confidence);

            tvRank.setText("#" + (i + 1));
            tvLabel.setText(capitalize(labelName));
            tvConfidence.setText(String.format(Locale.US, "%.1f%%", confidence * 100));
            progressConfidence.setProgress(percentage);

            predictionsContainer.addView(itemView);
        }
    }

    private String getLabelName(int index) {
        if (labels.isEmpty()) return "Class " + index;
        if (index >= 0 && index < labels.size()) {
            return labels.get(index);
        }
        return "Class " + index;
    }

    private String capitalize(String str) {
        if (str == null || str.isEmpty()) return "";
        return str.substring(0, 1).toUpperCase() + str.substring(1);
    }

    private int[] topIndices(float[] scores, int count) {
        Integer[] indices = new Integer[scores.length];
        for (int i = 0; i < scores.length; i++) indices[i] = i;
        Arrays.sort(indices, (a, b) -> Float.compare(scores[b], scores[a]));
        int[] top = new int[Math.min(count, scores.length)];
        for (int i = 0; i < top.length; i++) top[i] = indices[i];
        return top;
    }

    @Override
    protected void onDestroy() {
        if (interpreter != null) interpreter.close();
        super.onDestroy();
    }
}
