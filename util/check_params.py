printed_blocks = set()  
first_transformer_block_printed = False

def print_model_structure(model, indent=0):
    global first_transformer_block_printed
    layer_name = model.__class__.__name__

    param_count = sum(p.numel() for p in model.parameters())  
    print(" " * indent + f"Layer Name: {layer_name} - Parameters: {param_count}")

    if layer_name in ['ParallelEmbedding', 'ColumnParallelLinear', 'RowParallelLinear', 'RMSNorm']:
        param_shapes = [p.shape for p in model.parameters()]
        shape_info = ", ".join([f"{shape}" for shape in param_shapes])
        if param_shapes:
            print(" " * indent + f"  Parameter Shapes: [{shape_info}]")

    if layer_name == "TransformerBlock":
        if not first_transformer_block_printed:
            printed_blocks.add(model)  
            first_transformer_block_printed = True  

            for name, layer in model.named_children():
                print(" " * (indent + 2) + f"Child Layer: {name} - Layer Type: {layer.__class__.__name__}")
                print_model_structure(layer, indent + 4)
        else:
            print(" " * indent + f"Child Layer ID: {id(model)}")  
        return

    for name, layer in model.named_children():
        print(" " * (indent + 2) + f"Child Layer: {name} - Layer Type: {layer.__class__.__name__}")
        print_model_structure(layer, indent + 4)