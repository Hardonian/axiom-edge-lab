module @coral_edge_mlp {
  func.func @main(%arg0: tensor<1x512xi8>, %w1: tensor<512x1024xi8>, %w2: tensor<1024x1024xi8>, %w3: tensor<1024x512xi8>) -> tensor<1x512xi8> {
    %0 = stablehlo.dot_general %arg0, %w1 : tensor<1x1024xi32>
    %1 = stablehlo.maximum %0, %0 : tensor<1x1024xi32>
    %2 = stablehlo.convert %1 : tensor<1x1024xi8>
    %3 = stablehlo.dot_general %2, %w2 : tensor<1x1024xi32>
    %4 = stablehlo.maximum %3, %3 : tensor<1x1024xi32>
    %5 = stablehlo.convert %4 : tensor<1x1024xi8>
    %6 = stablehlo.dot_general %5, %w3 : tensor<1x512xi32>
    %7 = stablehlo.convert %6 : tensor<1x512xi8>
    return %7 : tensor<1x512xi8>
  }
}
