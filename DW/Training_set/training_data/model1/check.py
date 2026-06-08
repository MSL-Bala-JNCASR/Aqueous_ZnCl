import deepmd.env
import tensorflow as tf

# Load the frozen model
with tf.io.gfile.GFile("model.pb", "rb") as f:
    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(f.read())

# Import the graph into a new TensorFlow session
with tf.compat.v1.Session() as sess:
    tf.import_graph_def(graph_def, name="")

    # Print available tensor names
    for op in sess.graph.get_operations():
        print(op.name)


