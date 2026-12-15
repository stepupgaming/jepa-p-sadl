extends Node

func _find_skeleton(node: Node) -> Skeleton3D:
	if node is Skeleton3D:
		return node
	for c in node.get_children():
		var s := _find_skeleton(c)
		if s != null:
			return s
	return null

func _b_to_arr(b: Basis) -> Array:
	return [
		[b.x.x, b.y.x, b.z.x],
		[b.x.y, b.y.y, b.z.y],
		[b.x.z, b.y.z, b.z.z],
	]

func _v_to_arr(v: Vector3) -> Array:
	return [v.x, v.y, v.z]

func _ready() -> void:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var glb_path := ProjectSettings.globalize_path("res://assets/mannequin.glb")
	print("Loading GLB: ", glb_path)
	var err := doc.append_from_file(glb_path, state)
	if err != OK:
		push_error("Failed to load mannequin.glb: " + str(err))
		get_tree().quit(1)
		return
	var root := doc.generate_scene(state)
	add_child(root)
	var skel := _find_skeleton(root)
	if skel == null:
		push_error("No Skeleton3D found!")
		get_tree().quit(1)
		return

	var skel_gt := skel.global_transform
	var bones := []
	for i in range(skel.get_bone_count()):
		var bname := skel.get_bone_name(i)
		var pidx := skel.get_bone_parent(i)
		var pname := skel.get_bone_name(pidx) if pidx >= 0 else ""
		var lr := skel.get_bone_rest(i)
		var gr := skel.get_bone_global_rest(i)
		var wr := skel_gt * gr
		bones.append({
			"idx": i,
			"name": bname,
			"parent_idx": pidx,
			"parent_name": pname,
			"local_origin": _v_to_arr(lr.origin),
			"local_basis": _b_to_arr(lr.basis),
			"global_origin": _v_to_arr(gr.origin),
			"global_basis": _b_to_arr(gr.basis),
			"world_origin": _v_to_arr(wr.origin),
		})

	var out := {
		"bone_count": skel.get_bone_count(),
		"skeleton_global_origin": _v_to_arr(skel_gt.origin),
		"skeleton_global_basis": _b_to_arr(skel_gt.basis),
		"bones": bones,
	}
	var out_path := ProjectSettings.globalize_path("res://rig_spec.json")
	var f := FileAccess.open(out_path, FileAccess.WRITE)
	f.store_string(JSON.stringify(out, "  "))
	f.close()
	print("Exported ", skel.get_bone_count(), " bones to ", out_path)
	get_tree().quit(0)
