/**
 * BitNet benchmark implementation
 */

#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>

/* Constants */
#  define EPSILON 1e-6f
#  define QUANT_SCALE 127.0f
#  define QUANT_MIN -128.0f
#  define QUANT_MAX 127.0f


void bitnet(
    float out[512][10000],
    float x_in[512][1024],
    float q_weights[6][1024][1024],
    float k_weights[6][1024][1024],
    float v_weights[6][1024][1024],
    float o_weights[6][1024][1024],
    float ff1_weights[6][4096][1024],
    float ff2_weights[6][1024][4096],
    float q_biases[6][1024],
    float k_biases[6][1024],
    float v_biases[6][1024],
    float o_biases[6][1024],
    float ff1_biases[6][4096],
    float ff2_biases[6][1024],
    /* Output head weights */
    float output_weight[10000][1024],
    float output_bias[10000],
    /* Temporary buffers attention computation */
    float similarity[512][512],
    float attention[512][512])
{
  int l;
  int i;
  int j;
  int k;
  int h;
  int d;
  int kv_idx;
  int g;

  {
  float x_norm[512][1024];
  float x_transformed[512][1024];
  float x_temp[512][1024];
  float output_norm[512][1024];
  float swap[512][1024];
  float mean;
  float var;
  float std;
  float diff;
  float rms;
  float max_val;

  /* Extract weights for this layer into temporary 2D arrays */
  float q_w[1024][1024];
  float k_w[1024][1024];
  float v_w[1024][1024];
  float o_w[1024][1024];
  float ff1_w[4096][1024];
  float ff2_w[1024][4096];
  float q_b[1024];
  float k_b[1024];
  float v_b[1024];
  float o_b[1024];
  float ff1_b[4096];
  float ff2_b[1024];

  
  /* Post-embedding layer norm (INLINED) */

  for (i = 0; i < 512; i++) {
    mean = 0.0;
    var = 0.0;
    
    /* Compute mean */
    for (j = 0; j < 1024; j++) {
      mean += x_in[i][j];
    }
    mean = mean / (float)1024;
    
    /* Compute variance */
    for (j = 0; j < 1024; j++) {
      diff = x_in[i][j] - mean;
      var += diff * diff;
    }
    var = var / (float)1024;
    std = sqrtf(var + 1e-5);
    
    /* Normalize */
    for (j = 0; j < 1024; j++) {
      x_norm[i][j] = (x_in[i][j] - mean) / std;
    }
  }

  
  /* Copy to working buffer */

  for (i = 0; i < 512; i++) {
    for (j = 0; j < 1024; j++) {
      x_transformed[i][j] = x_norm[i][j];
    }
  }

  
  /* Apply transformer blocks 6 times */
  for (l = 0; l < 6; l++) {
    
    /* Copy weights and biases for layer l */

    for (i = 0; i < 1024; i++) {
      for (j = 0; j < 1024; j++) {
        q_w[i][j] = q_weights[l][i][j];
      }
    }
    for (i = 0; i < (1024 / 8 * 4); i++) {
      for (j = 0; j < 1024; j++) {
        k_w[i][j] = k_weights[l][i][j];
        v_w[i][j] = v_weights[l][i][j];
      }
    }
    for (i = 0; i < 1024; i++) {
      for (j = 0; j < 1024; j++) {
        o_w[i][j] = o_weights[l][i][j];
      }
    }
    for (i = 0; i < 4096; i++) {
      for (j = 0; j < 1024; j++) {
        ff1_w[i][j] = ff1_weights[l][i][j];
      }
    }
    for (i = 0; i < 1024; i++) {
      for (j = 0; j < 4096; j++) {
        ff2_w[i][j] = ff2_weights[l][i][j];
      }
    }
    for (i = 0; i < 1024; i++) {
      q_b[i] = q_biases[l][i];
      o_b[i] = o_biases[l][i];
    }
    for (i = 0; i < (1024 / 8 * 4); i++) {
      k_b[i] = k_biases[l][i];
      v_b[i] = v_biases[l][i];
    }
    for (i = 0; i < 4096; i++) {
      ff1_b[i] = ff1_biases[l][i];
    }
    for (i = 0; i < 1024; i++) {
      ff2_b[i] = ff2_biases[l][i];
    }

    
    /* ========== TRANSFORMER BLOCK (INLINED) ========== */
    /* Attention with residual - INLINE bit_mgqa */
    float attn_out[512][1024];
    float ff_out[512][1024];
    float norm_out[512][1024];
    int kv_embed_dim_computed;
    
    kv_embed_dim_computed = 1024 / 8 * 4;
    
    /* ========== BIT_MGQA (INLINED) ========== */
    /* Project Q, K, V using BitLinear - INLINE bit_linear calls */
    float q[512][1024];
    float k[512][1024];
    float v[512][1024];
    float attn_out_mgqa[512][1024];
    
    /* BitLinear for Q - INLINED */
    {
      float x_norm_q[512][1024];
      float x_quant_q[512][1024];
      float w_quant_q[1024][1024];
      float scale_q;
      
      scale_q = 1.0 / sqrtf(1024.0);
      
      /* RMS Normalization */

      for (i = 0; i < 512; i++) {
        rms = 0.0;
        for (j = 0; j < 1024; j++) {
          rms += x_transformed[i][j] * x_transformed[i][j];
        }
        rms = sqrtf(rms / (float)1024 + EPSILON);
        for (j = 0; j < 1024; j++) {
          x_norm_q[i][j] = x_transformed[i][j] / rms * scale_q;
        }
      }

      
      /* Activation quantization */
      /*
      for (i = 0; i < 512; i++) {
        max_val = 0.0;
        for (j = 0; j < 1024; j++) {
          float abs_val;
          abs_val = fabsf(x_norm_q[i][j]);
          if (abs_val > max_val) {
            max_val = abs_val;
          }
        }
        max_val = (max_val > 1e-5 ? max_val : 1e-5);
        float quant_scale;
        quant_scale = QUANT_SCALE / max_val;
        
        for (j = 0; j < 1024; j++) {
          float quantized;
          quantized = ((x_norm_q[i][j] * quant_scale) >= 0.0 ? (float)((int)((x_norm_q[i][j] * quant_scale) + 0.5)) : (float)((int)((x_norm_q[i][j] * quant_scale) - 0.5)));
          quantized = (((quantized < QUANT_MAX ? quantized : QUANT_MAX) > QUANT_MIN ? (quantized < QUANT_MAX ? quantized : QUANT_MAX) : QUANT_MIN));
          x_quant_q[i][j] = quantized / quant_scale;
        }
      }
      */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          x_quant_q[i][j] = x_norm_q[i][j];
        }
      }

      
      /* Weight quantization */
      /*
      float mean_abs_q = 0.0;

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          mean_abs_q += fabsf(q_w[i][j]);
        }
      }
      mean_abs_q = mean_abs_q / ((float)1024 * (float)1024);
      
      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          float sign = (q_w[i][j] >= 0.0) ? 1.0 : -1.0;
          w_quant_q[i][j] = sign * mean_abs_q;
        }
      }
      */

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          w_quant_q[i][j] = q_w[i][j];
        }
      }

      
      /* Linear transformation */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          q[i][j] = q_b[j];
          for (int kk = 0; kk < 1024; kk++) {
            q[i][j] += x_quant_q[i][kk] * w_quant_q[j][kk];
          }
        }
      }

    }
    
    /* BitLinear for K - INLINED */
    {
      float x_norm_k[512][1024];
      float x_quant_k[512][1024];
      float w_quant_k[1024][1024];
      float scale_k;
      
      scale_k = 1.0 / sqrtf((float)1024);
      
      /* RMS Normalization */

      for (i = 0; i < 512; i++) {
        float rms;
        rms = 0.0;
        for (j = 0; j < 1024; j++) {
          rms += x_transformed[i][j] * x_transformed[i][j];
        }
        rms = sqrtf(rms / (float)1024 + EPSILON);
        for (j = 0; j < 1024; j++) {
          x_norm_k[i][j] = x_transformed[i][j] / rms * scale_k;
        }
      }

      
      /* Activation quantization */
      /*
      for (i = 0; i < 512; i++) {
        float max_val = 0.0;
        for (j = 0; j < 1024; j++) {
          float abs_val;
          abs_val = fabsf(x_norm_k[i][j]);
          if (abs_val > max_val) {
            max_val = abs_val;
          }
        }
        max_val = (max_val > 1e-5 ? max_val : 1e-5);
        float quant_scale;
        quant_scale = QUANT_SCALE / max_val;
        
        for (j = 0; j < 1024; j++) {
          float quantized;
          quantized = ((x_norm_k[i][j] * quant_scale) >= 0.0 ? (float)((int)((x_norm_k[i][j] * quant_scale) + 0.5)) : (float)((int)((x_norm_k[i][j] * quant_scale) - 0.5)));
          quantized = (((quantized < QUANT_MAX ? quantized : QUANT_MAX) > QUANT_MIN ? (quantized < QUANT_MAX ? quantized : QUANT_MAX) : QUANT_MIN));
          x_quant_k[i][j] = quantized / quant_scale;
        }
      }
      */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          x_quant_k[i][j] = x_norm_k[i][j];
        }
      }

      
      /* Weight quantization */
      /*
      float mean_abs_k = 0.0;

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          mean_abs_k += fabsf(k_w[i][j]);
        }
      }
      mean_abs_k = mean_abs_k / ((float)1024 * (float)1024);
      
      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          float sign = (k_w[i][j] >= 0.0) ? 1.0 : -1.0;
          w_quant_k[i][j] = sign * mean_abs_k;
        }
      }
      */

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          w_quant_k[i][j] = k_w[i][j];
        }
      }

      
      /* Linear transformation */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          k[i][j] = k_b[j];
          for (int kk = 0; kk < 1024; kk++) {
            k[i][j] += x_quant_k[i][kk] * w_quant_k[j][kk];
          }
        }
      }

    }
    
    /* BitLinear for V - INLINED */
    {
      float x_norm_v[512][1024];
      float x_quant_v[512][1024];
      float w_quant_v[1024][1024];
      float scale_v;
      
      scale_v = 1.0 / sqrtf((float)1024);
      
      /* RMS Normalization */

      for (i = 0; i < 512; i++) {
        float rms;
        rms = 0.0;
        for (j = 0; j < 1024; j++) {
          rms += x_transformed[i][j] * x_transformed[i][j];
        }
        rms = sqrtf(rms / (float)1024 + EPSILON);
        for (j = 0; j < 1024; j++) {
          x_norm_v[i][j] = x_transformed[i][j] / rms * scale_v;
        }
      }

      
      /* Activation quantization */
      /*
      for (i = 0; i < 512; i++) {
        float max_val = 0.0;
        for (j = 0; j < 1024; j++) {
          float abs_val;
          abs_val = fabsf(x_norm_v[i][j]);
          if (abs_val > max_val) {
            max_val = abs_val;
          }
        }
        max_val = (max_val > 1e-5 ? max_val : 1e-5);
        float quant_scale;
        quant_scale = QUANT_SCALE / max_val;
        
        for (j = 0; j < 1024; j++) {
          float quantized;
          quantized = ((x_norm_v[i][j] * quant_scale) >= 0.0 ? (float)((int)((x_norm_v[i][j] * quant_scale) + 0.5)) : (float)((int)((x_norm_v[i][j] * quant_scale) - 0.5)));
          quantized = (((quantized < QUANT_MAX ? quantized : QUANT_MAX) > QUANT_MIN ? (quantized < QUANT_MAX ? quantized : QUANT_MAX) : QUANT_MIN));
          x_quant_v[i][j] = quantized / quant_scale;
        }
      }
      */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          x_quant_v[i][j] = x_norm_v[i][j];
        }
      }

      
      /* Weight quantization */
      /*
      float mean_abs_v = 0.0;

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          mean_abs_v += fabsf(v_w[i][j]);
        }
      }
      mean_abs_v = mean_abs_v / ((float)1024 * (float)1024);
      
      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          float sign = (v_w[i][j] >= 0.0) ? 1.0 : -1.0;
          w_quant_v[i][j] = sign * mean_abs_v;
        }
      }
      */

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          w_quant_v[i][j] = v_w[i][j];
        }
      }

      
      /* Linear transformation */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          v[i][j] = v_b[j];
          for (int kk = 0; kk < 1024; kk++) {
            v[i][j] += x_quant_v[i][kk] * w_quant_v[j][kk];
          }
        }
      }

    }
    
    /* Compute grouped query attention - INLINE gqa_attention */
    {
      /* Reshape Q, K, V from 2D to 3D (heads, 512, 128) */
      float q_3d[8][512][128];
      float k_3d[4][512][128];
      float v_3d[4][512][128];
      float k_expanded[8][512][128];
      float v_expanded[8][512][128];
      float attn_out_3d[8][512][128];
      
      /* Reshape query to 3D */

      for (h = 0; h < 8; h++) {
        for (i = 0; i < 512; i++) {
          for (d = 0; d < 128; d++) {
            q_3d[h][i][d] = q[i][h * 128 + d];
          }
        }
      }

      
      /* Reshape key and value to 3D */

      for (h = 0; h < 4; h++) {
        for (i = 0; i < 512; i++) {
          for (d = 0; d < 256; d++) {
            k_3d[h][i][d] = k[i][h * 256 + d];
            v_3d[h][i][d] = v[i][h * 256 + d];
          }
        }
      }

      


      for (kv_idx = 0; kv_idx < 4; kv_idx++) {
        for (g = 0; g < (8 / 4); g++) {
          for (i = 0; i < 512; i++) {
            for (d = 0; d < 128; d++) {
              k_expanded[kv_idx * 2 + g][i][d] = k_3d[kv_idx][i][d];
              v_expanded[kv_idx * 2 + g][i][d] = v_3d[kv_idx][i][d];
            }
          }
        }
      }
      
      /* Compute attention for each head - INLINE scaled_dot_product_attention_head */
      float q_head[512][128];
      float k_head[512][128];
      float v_head[512][128];
      float attn_head[512][128];
      
      for (h = 0; h < 8; h++) {
        /* Extract head h data */

        for (i = 0; i < 512; i++) {
          for (j = 0; j < 128; j++) {
            q_head[i][j] = q_3d[h][i][j];
            k_head[i][j] = k_expanded[h][i][j];
            v_head[i][j] = v_expanded[h][i][j];
          }
        }

        
        /* Scaled dot-product attention - INLINED */
        float scale_attn;
        
        scale_attn = 1.0 / sqrtf((float)128);
        
        /* Compute similarity: Q @ K^T */
        for (i = 0; i < 512; i++) {
          for (j = 0; j < 512; j++) {
            similarity[i][j] = 0.0;
            for (int kk = 0; kk < 128; kk++) {
              similarity[i][j] += q_head[i][kk] * k_head[j][kk] * scale_attn;
            }
          }
        }
        
        /* Softmax over sequence dimension */
        /* Note: Max finding with conditionals is non-affine, so we use a simplified version */
        for (i = 0; i < 512; i++) {
          float sum_exp;
          sum_exp = 0.0;
          for (j = 0; j < 512; j++) {
            attention[i][j] = expf(similarity[i][j]);
            sum_exp += attention[i][j];
          }
          
          for (j = 0; j < 512; j++) {
            attention[i][j] = attention[i][j] / sum_exp;
          }
        }
        
        /* Apply attention to values: attention @ V */
        for (i = 0; i < 512; i++) {
          for (j = 0; j < 128; j++) {
            attn_head[i][j] = 0.0;
            for (int kk = 0; kk < 512; kk++) {
              attn_head[i][j] += attention[i][kk] * v_head[kk][j];
            }
          }
        }

        
        /* Copy result back to 3D array */

        for (i = 0; i < 512; i++) {
          for (j = 0; j < 128; j++) {
            attn_out_3d[h][i][j] = attn_head[i][j];
          }
        }

      }
      
      /* Reshape output from 3D back to 2D */

      for (i = 0; i < 512; i++) {
        for (h = 0; h < 8; h++) {
          for (d = 0; d < 128; d++) {
            attn_out_mgqa[i][h * 128 + d] = attn_out_3d[h][i][d];
          }
        }
      }

    }
    
    /* Apply layer norm before output projection - INLINED */
    float attn_norm[512][1024];

    for (i = 0; i < 512; i++) {
      float mean;
      float var;
      mean = 0.0;
      var = 0.0;
      
      for (j = 0; j < 1024; j++) {
        mean += attn_out_mgqa[i][j];
      }
      mean = mean / (float)1024;
      
      for (j = 0; j < 1024; j++) {
        float diff;
        diff = attn_out_mgqa[i][j] - mean;
        var += diff * diff;
      }
      var = var / (float)1024;
      float std;
      std = sqrtf(var + 1e-5);
      
      for (j = 0; j < 1024; j++) {
        attn_norm[i][j] = (attn_out_mgqa[i][j] - mean) / std;
      }
    }

    
    /* Output projection - BitLinear INLINED */
    {
      float x_norm_o[512][1024];
      float x_quant_o[512][1024];
      float w_quant_o[1024][1024];
      float scale_o;
      
      scale_o = 1.0 / sqrtf((float)1024);
      
      /* RMS Normalization */

      for (i = 0; i < 512; i++) {
        float rms;
        rms = 0.0;
        for (j = 0; j < 1024; j++) {
          rms += attn_norm[i][j] * attn_norm[i][j];
        }
        rms = sqrtf(rms / (float)1024 + EPSILON);
        for (j = 0; j < 1024; j++) {
          x_norm_o[i][j] = attn_norm[i][j] / rms * scale_o;
        }
      }

      
      /* Activation quantization */
      /*
      for (i = 0; i < 512; i++) {
        float max_val = 0.0;
        for (j = 0; j < 1024; j++) {
          float abs_val;
          abs_val = fabsf(x_norm_o[i][j]);
          if (abs_val > max_val) {
            max_val = abs_val;
          }
        }
        max_val = (max_val > 1e-5 ? max_val : 1e-5);
        float quant_scale;
        quant_scale = QUANT_SCALE / max_val;
        
        for (j = 0; j < 1024; j++) {
          float quantized;
          quantized = ((x_norm_o[i][j] * quant_scale) >= 0.0 ? (float)((int)((x_norm_o[i][j] * quant_scale) + 0.5)) : (float)((int)((x_norm_o[i][j] * quant_scale) - 0.5)));
          quantized = (((quantized < QUANT_MAX ? quantized : QUANT_MAX) > QUANT_MIN ? (quantized < QUANT_MAX ? quantized : QUANT_MAX) : QUANT_MIN));
          x_quant_o[i][j] = quantized / quant_scale;
        }
      }
      */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          x_quant_o[i][j] = x_norm_o[i][j];
        }
      }

      
      /* Weight quantization */
      /*
      float mean_abs_o = 0.0;

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          mean_abs_o += fabsf(o_w[i][j]);
        }
      }
      mean_abs_o = mean_abs_o / ((float)1024 * (float)1024);
      
      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          float sign = (o_w[i][j] >= 0.0) ? 1.0 : -1.0;
          w_quant_o[i][j] = sign * mean_abs_o;
        }
      }
      */

      for (i = 0; i < 1024; i++) {
        for (j = 0; j < 1024; j++) {
          w_quant_o[i][j] = o_w[i][j];
        }
      }

      
      /* Linear transformation */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 1024; j++) {
          attn_out[i][j] = o_b[j];
          for (int kk = 0; kk < 1024; kk++) {
            attn_out[i][j] += x_quant_o[i][kk] * w_quant_o[j][kk];
          }
        }
      }

    }
    
    /* Residual connection */
    float attn_residual[512][1024];

    for (i = 0; i < 512; i++) {
      for (j = 0; j < 1024; j++) {
        attn_residual[i][j] = x_transformed[i][j] + attn_out[i][j];
      }
    }

    
    /* Layer norm after attention residual - INLINED */

    for (i = 0; i < 512; i++) {
      float mean;
      float var;
      mean = 0.0;
      var = 0.0;
      
      for (j = 0; j < 1024; j++) {
        mean += attn_residual[i][j];
      }
      mean = mean / (float)1024;
      
      for (j = 0; j < 1024; j++) {
        float diff;
        diff = attn_residual[i][j] - mean;
        var += diff * diff;
      }
      var = var / (float)1024;
      float std;
      std = sqrtf(var + 1e-5);
      
      for (j = 0; j < 1024; j++) {
        norm_out[i][j] = (attn_residual[i][j] - mean) / std;
      }
    }

    
    /* Feed-forward with residual - INLINE bit_feedforward */
    {
      float ff1_out[512][4096];
      float activated[512][4096];
      
      /* First linear layer: 1024 -> 4096 - INLINE bit_linear_ff_out */
      {
        float x_norm_ff1[512][1024];
        float x_quant_ff1[512][1024];
        float w_quant_ff1[4096][1024];
        float scale_ff1;
        
        scale_ff1 = 1.0 / sqrtf((float)1024);
        
        /* RMS Normalization */

        for (i = 0; i < 512; i++) {
          float rms;
          rms = 0.0;
          for (j = 0; j < 1024; j++) {
            rms += norm_out[i][j] * norm_out[i][j];
          }
          rms = sqrtf(rms / (float)1024 + EPSILON);
          for (j = 0; j < 1024; j++) {
            x_norm_ff1[i][j] = norm_out[i][j] / rms * scale_ff1;
          }
        }

        
        /* Activation quantization */
        /*
        for (i = 0; i < 512; i++) {
          float max_val;
          max_val = 0.0;
          for (j = 0; j < 1024; j++) {
            float abs_val;
            abs_val = fabsf(x_norm_ff1[i][j]);
            if (abs_val > max_val) {
              max_val = abs_val;
            }
          }
          max_val = (max_val > 1e-5 ? max_val : 1e-5);
          float quant_scale;
          quant_scale = QUANT_SCALE / max_val;
          
          for (j = 0; j < 1024; j++) {
            float quantized;
            quantized = ((x_norm_ff1[i][j] * quant_scale) >= 0.0 ? (float)((int)((x_norm_ff1[i][j] * quant_scale) + 0.5)) : (float)((int)((x_norm_ff1[i][j] * quant_scale) - 0.5)));
            quantized = (((quantized < QUANT_MAX ? quantized : QUANT_MAX) > QUANT_MIN ? (quantized < QUANT_MAX ? quantized : QUANT_MAX) : QUANT_MIN));
            x_quant_ff1[i][j] = quantized / quant_scale;
          }
        }
        */

        for (i = 0; i < 512; i++) {
          for (j = 0; j < 1024; j++) {
            x_quant_ff1[i][j] = x_norm_ff1[i][j];
          }
        }

        
        /* Weight quantization */
        /*
        float mean_abs_ff1;
        mean_abs_ff1 = 0.0;

        for (i = 0; i < 4096; i++) {
          for (j = 0; j < 1024; j++) {
            mean_abs_ff1 += fabsf(ff1_w[i][j]);
          }
        }
        mean_abs_ff1 = mean_abs_ff1 / ((float)4096 * (float)1024);
        
        for (i = 0; i < 4096; i++) {
          for (j = 0; j < 1024; j++) {
            float sign;
            sign = (ff1_w[i][j] >= 0.0) ? 1.0 : -1.0;
            w_quant_ff1[i][j] = sign * mean_abs_ff1;
          }
        }
        */

        for (i = 0; i < 4096; i++) {
          for (j = 0; j < 1024; j++) {
            w_quant_ff1[i][j] = ff1_w[i][j];
          }
        }

        
        /* Linear transformation */

        for (i = 0; i < 512; i++) {
          for (j = 0; j < 4096; j++) {
            ff1_out[i][j] = ff1_b[j];
            for (int kk = 0; kk < 1024; kk++) {
              ff1_out[i][j] += x_quant_ff1[i][kk] * w_quant_ff1[j][kk];
            }
          }
        }

      }
      
      /* SiLU (Swish) activation */

      for (i = 0; i < 512; i++) {
        for (j = 0; j < 4096; j++) {
          float x;
          x = ff1_out[i][j];
          float silu;
          silu = x / (1.0 + expf(-x));
          activated[i][j] = silu;
        }
      }

      
      /* Post-activation layer norm - INLINED */
      float activated_norm[512][4096];

      for (i = 0; i < 512; i++) {
        float mean;
        float var;
        mean = 0.0;
        var = 0.0;
        
        for (j = 0; j < 4096; j++) {
          mean += activated[i][j];
        }
        mean = mean / (float)4096;
        
        for (j = 0; j < 4096; j++) {
          float diff;
          diff = activated[i][j] - mean;
          var += diff * diff;
        }
        var = var / (float)4096;
        float std;
        std = sqrtf(var + 1e-5);
        
        for (j = 0; j < 4096; j++) {
          activated_norm[i][j] = (activated[i][j] - mean) / std;
        }
      }

      
      /* Second linear layer: 4096 -> 1024 - INLINE bit_linear_ff_in */
      {
        float x_norm_ff2[512][4096];
        float x_quant_ff2[512][4096];
        float w_quant_ff2[1024][4096];
        float scale_ff2;
        
        scale_ff2 = 1.0 / sqrtf((float)4096);
        
        /* RMS Normalization */

        for (i = 0; i < 512; i++) {
          float rms;
          rms = 0.0;
          for (j = 0; j < 4096; j++) {
            rms += activated_norm[i][j] * activated_norm[i][j];
          }
          rms = sqrtf(rms / (float)4096 + EPSILON);
          for (j = 0; j < 4096; j++) {
            x_norm_ff2[i][j] = activated_norm[i][j] / rms * scale_ff2;
          }
        }

        
        /* Activation quantization */
        /*
        for (i = 0; i < 512; i++) {
          float max_val;
          max_val = 0.0;
          for (j = 0; j < 4096; j++) {
            float abs_val;
            abs_val = fabsf(x_norm_ff2[i][j]);
            if (abs_val > max_val) {
              max_val = abs_val;
            }
          }
          max_val = (max_val > 1e-5 ? max_val : 1e-5);
          float quant_scale;
          quant_scale = QUANT_SCALE / max_val;
          
          for (j = 0; j < 4096; j++) {
            float quantized;
            quantized = ((x_norm_ff2[i][j] * quant_scale) >= 0.0 ? (float)((int)((x_norm_ff2[i][j] * quant_scale) + 0.5)) : (float)((int)((x_norm_ff2[i][j] * quant_scale) - 0.5)));
            quantized = (((quantized < QUANT_MAX ? quantized : QUANT_MAX) > QUANT_MIN ? (quantized < QUANT_MAX ? quantized : QUANT_MAX) : QUANT_MIN));
            x_quant_ff2[i][j] = quantized / quant_scale;
          }
        }
        */

        for (i = 0; i < 512; i++) {
          for (j = 0; j < 4096; j++) {
            x_quant_ff2[i][j] = x_norm_ff2[i][j];
          }
        }

        
        /* Weight quantization */
        /*
        float mean_abs_ff2;
        mean_abs_ff2 = 0.0;

        for (i = 0; i < 1024; i++) {
          for (j = 0; j < 4096; j++) {
            mean_abs_ff2 += fabsf(ff2_w[i][j]);
          }
        }
        mean_abs_ff2 = mean_abs_ff2 / ((float)1024 * (float)4096);
        
        for (i = 0; i < 1024; i++) {
          for (j = 0; j < 4096; j++) {
            float sign;
            sign = (ff2_w[i][j] >= 0.0) ? 1.0 : -1.0;
            w_quant_ff2[i][j] = sign * mean_abs_ff2;
          }
        }
        */

        for (i = 0; i < 1024; i++) {
          for (j = 0; j < 4096; j++) {
            w_quant_ff2[i][j] = ff2_w[i][j];
          }
        }

        
        /* Linear transformation */

        for (i = 0; i < 512; i++) {
          for (j = 0; j < 1024; j++) {
            ff_out[i][j] = ff2_b[j];
            for (int kk = 0; kk < 4096; kk++) {
              ff_out[i][j] += x_quant_ff2[i][kk] * w_quant_ff2[j][kk];
            }
          }
        }

      }
    }
    
    /* Residual connection for feed-forward */

    for (i = 0; i < 512; i++) {
      for (j = 0; j < 1024; j++) {
        x_temp[i][j] = norm_out[i][j] + ff_out[i][j];
      }
    }

    
    /* Swap buffers for next iteration */
    for (i = 0; i < 512; i++) {
      for (j = 0; j < 1024; j++) {
        swap[i][j] = x_transformed[i][j];
        x_transformed[i][j] = x_temp[i][j];
        x_temp[i][j] = swap[i][j];
      }
    }
  }
  
  /* Output head: layer norm + linear projection to 10000 */
  /* Layer norm - INLINED */

  for (i = 0; i < 512; i++) {
    float mean;
    float var;
    mean = 0.0;
    var = 0.0;
    
    for (j = 0; j < 1024; j++) {
      mean += x_transformed[i][j];
    }
    mean = mean / (float)1024;
    
    for (j = 0; j < 1024; j++) {
      float diff;
      diff = x_transformed[i][j] - mean;
      var += diff * diff;
    }
    var = var / (float)1024;
    float std;
    std = sqrtf(var + 1e-5);

    for (j = 0; j < 1024; j++) {
      output_norm[i][j] = (x_transformed[i][j] - mean) / std;
    }
  }

  
  /* Linear projection to 10000 */

  for (i = 0; i < 512; i++) {
    for (j = 0; j < 10000; j++) {
      out[i][j] = output_bias[j];
      for (int kk = 0; kk < 1024; kk++) {
        out[i][j] += output_norm[i][kk] * output_weight[j][kk];
      }
    }
  }
}
}

