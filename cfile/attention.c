void kernel_attention(float scale, float out[200][220], float input[200][240], float W_q[240][240], float W_k[240][240], float W_v[240][220], float b_q[240], float b_k[240], float b_v[220],float Q[200][240],float K[200][240],float V[200][220],float scores[200][200],float maxval[200],float sum_exp[200])
{
  int i;
  int j;
  int k;

{
    for (i = 0; i < 200; i++) {
      for (j = 0; j < 240; j++) {
        Q[i][j] = b_q[j];
        K[i][j] = b_k[j];
        for (k = 0; k < 240; k++) {
          Q[i][j] += input[i][k] * W_q[k][j];
          K[i][j] += input[i][k] * W_k[k][j];
        }
      }
    }

    for (i = 0; i < 200; i++) {
      for (j = 0; j < 220; j++) {
        V[i][j] = b_v[j];
        for (k = 0; k < 240; k++) {
          V[i][j] += input[i][k] * W_v[k][j];
        }
      }
    }
    
    // Compute Q @ K^T to get attention scores
    for (i = 0; i < 200; i++) {
      maxval[i] = -1e30;
      for (j = 0; j < 200; j++) {
        scores[i][j] = 0.0;
        for (k = 0; k < 240; k++) {
          scores[i][j] += Q[i][k] * K[j][k];
        }
        scores[i][j] *= scale;
        maxval[i] = scores[i][j] > maxval[i] ? scores[i][j] : maxval[i];
      }
    }
    
    // Softmax: find max and compute exponentials
    for (i = 0; i < 200; i++) {
      sum_exp[i] = 0.0;
      for (j = 0; j < 200; j++) {
        scores[i][j] = expf(scores[i][j] - maxval[i]);
        sum_exp[i] += scores[i][j];
      }
      scores[i][j] /= sum_exp[i];
    }    
    // Apply attention to values: scores @ V
    for (i = 0; i < 200; i++) {
      for (j = 0; j < 220; j++) {
        out[i][j] = 0.0;
        for (k = 0; k < 200; k++) {
          out[i][j] += scores[i][k] * V[k][j];
        }
      }
    }
  }
}