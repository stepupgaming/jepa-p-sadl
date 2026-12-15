extends Node3D

const FPS := 30.0
const PLAY_SECONDS := 3.6
const HOLD_SECONDS := 0.7

var data: Dictionary = {}
var clips: Array = []
var clip_idx := 0
var clip_time := 0.0

var skel: Skeleton3D = null
var bone_map: Dictionary = {}
var right_hand_idx := -1

# Articulated 5-finger wooden hand nodes
var hand_root: Node3D = null
var palm_mesh: MeshInstance3D = null
var seg_meshes: Array = []    # 10 phalanx cylinders (2 per finger x 5)
var joint_spheres: Array = [] # 10 walnut knuckle/PIP spheres
var tip_spheres: Array = []   # 5 fingertip contact indicators

# Scene props & obstacle
var obs_node: MeshInstance3D = null
var prop_nodes: Array = []    # [mug_root, orb_mesh, block_mesh]
var cam: Camera3D = null

# HUD labels
var lbl_title: Label = null
var lbl_phase: Label = null
var lbl_metrics: Label = null
var lbl_bench: Label = null
var badge_panel: PanelContainer = null

var wood_mat: StandardMaterial3D = null
var walnut_mat: StandardMaterial3D = null
var tip_ok_mat: StandardMaterial3D = null
var tip_bad_mat: StandardMaterial3D = null


func _find_skeleton(node: Node) -> Skeleton3D:
	if node is Skeleton3D:
		return node
	for c in node.get_children():
		var s := _find_skeleton(c)
		if s != null:
			return s
	return null


func _v3(a: Array) -> Vector3:
	return Vector3(float(a[0]), float(a[1]), float(a[2]))


func _q4(a: Array) -> Quaternion:
	return Quaternion(float(a[0]), float(a[1]), float(a[2]), float(a[3])).normalized()


func _ready() -> void:
	_setup_environment()
	_setup_table_and_props()
	_load_mannequin()
	_build_articulated_hand()
	_build_hud()
	_load_trajectories()
	if clips.size() > 0:
		_apply_clip_time(0, 0.0)


func _setup_environment() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.08, 0.10, 0.14)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.75, 0.80, 0.90)
	env.ambient_light_energy = 0.45
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.ssao_enabled = true

	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	# Key light (warm studio softbox)
	var key := DirectionalLight3D.new()
	key.light_color = Color(1.0, 0.96, 0.90)
	key.light_energy = 1.25
	key.shadow_enabled = true
	key.shadow_blur = 2.0
	key.rotation_degrees = Vector3(-42.0, -35.0, 0.0)
	add_child(key)

	# Rim light (cool studio accent)
	var rim := DirectionalLight3D.new()
	rim.light_color = Color(0.65, 0.82, 1.0)
	rim.light_energy = 0.75
	rim.rotation_degrees = Vector3(-25.0, 145.0, 0.0)
	add_child(rim)

	# Floor
	var floor_mi := MeshInstance3D.new()
	var floor_mesh := PlaneMesh.new()
	floor_mesh.size = Vector2(8.0, 8.0)
	floor_mi.mesh = floor_mesh
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.10, 0.12, 0.16)
	floor_mat.roughness = 0.85
	floor_mi.material_override = floor_mat
	add_child(floor_mi)

	# Studio Camera (3/4 front-right view of head, upper body, table, obstacle, prop)
	cam = Camera3D.new()
	cam.fov = 38.0
	cam.position = Vector3(-0.92, 1.58, 1.28)
	add_child(cam)
	cam.look_at(Vector3(-0.08, 1.15, 0.16), Vector3.UP)


func _setup_table_and_props() -> void:
	var table_y := 0.88
	var top_thick := 0.036

	# Dark oak tabletop
	var table_mat := StandardMaterial3D.new()
	table_mat.albedo_color = Color(0.24, 0.18, 0.14)
	table_mat.roughness = 0.55

	var top := MeshInstance3D.new()
	var top_box := BoxMesh.new()
	top_box.size = Vector3(1.10, top_thick, 0.62)
	top.mesh = top_box
	top.material_override = table_mat
	top.position = Vector3(-0.12, table_y - top_thick * 0.5, 0.34)
	add_child(top)

	# 4 dark steel legs
	var leg_mat := StandardMaterial3D.new()
	leg_mat.albedo_color = Color(0.14, 0.15, 0.18)
	leg_mat.metallic = 0.6
	leg_mat.roughness = 0.4
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 1.0]:
			var leg := MeshInstance3D.new()
			var lm := CylinderMesh.new()
			lm.top_radius = 0.018
			lm.bottom_radius = 0.015
			lm.height = table_y - top_thick
			leg.mesh = lm
			leg.material_override = leg_mat
			leg.position = Vector3(-0.12 + sx * 0.48, (table_y - top_thick) * 0.5, 0.34 + sz * 0.25)
			add_child(leg)

	# Translucent red obstacle barrier
	obs_node = MeshInstance3D.new()
	obs_node.mesh = BoxMesh.new()
	var obs_mat := StandardMaterial3D.new()
	obs_mat.albedo_color = Color(0.95, 0.18, 0.22, 0.45)
	obs_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	obs_mat.emission_enabled = true
	obs_mat.emission = Color(0.95, 0.12, 0.16)
	obs_mat.emission_energy_multiplier = 0.65
	obs_mat.roughness = 0.15
	obs_node.material_override = obs_mat
	add_child(obs_node)

	# Prop 0: Ceramic Coffee Mug (cylinder body + C-shaped torus handle)
	var mug_root := Node3D.new()
	var mug_mat := StandardMaterial3D.new()
	mug_mat.albedo_color = Color(0.16, 0.42, 0.78)
	mug_mat.roughness = 0.22
	mug_mat.metallic = 0.08

	var mug_body := MeshInstance3D.new()
	var cyl := CylinderMesh.new()
	cyl.top_radius = 0.041
	cyl.bottom_radius = 0.039
	cyl.height = 0.104
	cyl.radial_segments = 32
	mug_body.mesh = cyl
	mug_body.material_override = mug_mat
	mug_root.add_child(mug_body)

	# Espresso top disc
	var coffee := MeshInstance3D.new()
	var c_cyl := CylinderMesh.new()
	c_cyl.top_radius = 0.035
	c_cyl.bottom_radius = 0.035
	c_cyl.height = 0.004
	coffee.mesh = c_cyl
	var c_mat := StandardMaterial3D.new()
	c_mat.albedo_color = Color(0.10, 0.06, 0.04)
	c_mat.roughness = 0.12
	coffee.material_override = c_mat
	coffee.position = Vector3(0.0, 0.051, 0.0)
	mug_root.add_child(coffee)

	# C-shaped handle on -X side (torus rotated into XY plane)
	var handle := MeshInstance3D.new()
	var torus := TorusMesh.new()
	torus.inner_radius = 0.020
	torus.outer_radius = 0.035
	torus.rings = 24
	torus.ring_segments = 16
	handle.mesh = torus
	handle.material_override = mug_mat
	handle.rotation_degrees = Vector3(90.0, 0.0, 0.0)
	handle.position = Vector3(-0.042, 0.0, 0.0)
	mug_root.add_child(handle)
	add_child(mug_root)

	# Prop 1: Brushed Copper Orb
	var orb := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.046
	sm.height = 0.092
	orb.mesh = sm
	var orb_mat := StandardMaterial3D.new()
	orb_mat.albedo_color = Color(0.86, 0.56, 0.28)
	orb_mat.metallic = 0.72
	orb_mat.roughness = 0.28
	orb.material_override = orb_mat
	add_child(orb)

	# Prop 2: Sage Ceramic Rounded Block
	var blk := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(0.078, 0.102, 0.078)
	blk.mesh = bm
	var blk_mat := StandardMaterial3D.new()
	blk_mat.albedo_color = Color(0.22, 0.66, 0.56)
	blk_mat.roughness = 0.32
	blk.material_override = blk_mat
	add_child(blk)

	prop_nodes = [mug_root, orb, blk]


func _load_mannequin() -> void:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var glb_path := ProjectSettings.globalize_path("res://assets/mannequin.glb")
	if doc.append_from_file(glb_path, state) != OK:
		push_error("Failed to load mannequin.glb")
		return
	var root := doc.generate_scene(state)
	add_child(root)
	skel = _find_skeleton(root)
	if skel == null:
		push_error("No Skeleton3D found")
		return
	for i in range(skel.get_bone_count()):
		bone_map[skel.get_bone_name(i)] = i
	right_hand_idx = bone_map.get("RightHand", -1)
	if right_hand_idx >= 0:
		# Collapse only the static un-rigged wooden mitten mesh inside the walnut wrist ball!
		skel.set_bone_pose_scale(right_hand_idx, Vector3(0.001, 0.001, 0.001))


func _build_articulated_hand() -> void:
	wood_mat = StandardMaterial3D.new()
	wood_mat.albedo_color = Color(0.88, 0.81, 0.70)
	wood_mat.roughness = 0.52

	walnut_mat = StandardMaterial3D.new()
	walnut_mat.albedo_color = Color(0.30, 0.19, 0.11)
	walnut_mat.roughness = 0.42

	tip_ok_mat = StandardMaterial3D.new()
	tip_ok_mat.albedo_color = Color(0.18, 0.92, 0.58)
	tip_ok_mat.emission_enabled = true
	tip_ok_mat.emission = Color(0.12, 0.85, 0.48)
	tip_ok_mat.emission_energy_multiplier = 0.9

	tip_bad_mat = StandardMaterial3D.new()
	tip_bad_mat.albedo_color = Color(0.95, 0.35, 0.25)
	tip_bad_mat.emission_enabled = true
	tip_bad_mat.emission = Color(0.95, 0.25, 0.18)
	tip_bad_mat.emission_energy_multiplier = 0.8

	hand_root = Node3D.new()
	add_child(hand_root)

	# Carved wooden palm block
	palm_mesh = MeshInstance3D.new()
	var pm := BoxMesh.new()
	pm.size = Vector3(0.024, 0.082, 0.072)
	palm_mesh.mesh = pm
	palm_mesh.material_override = wood_mat
	hand_root.add_child(palm_mesh)

	# 10 phalanx cylinders (5 fingers x 2 segments) + 10 walnut joint balls + 5 tip spheres
	for i in range(10):
		var seg := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.0075 if (i % 2 == 1) else 0.0088
		cm.bottom_radius = 0.0088 if (i % 2 == 1) else 0.0095
		cm.height = 1.0
		seg.mesh = cm
		seg.material_override = wood_mat
		hand_root.add_child(seg)
		seg_meshes.append(seg)

		var jball := MeshInstance3D.new()
		var js := SphereMesh.new()
		js.radius = 0.0095 if (i % 2 == 0) else 0.0082
		js.height = js.radius * 2.0
		jball.mesh = js
		jball.material_override = walnut_mat
		hand_root.add_child(jball)
		joint_spheres.append(jball)

	for i in range(5):
		var ts := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.0085
		sm.height = 0.017
		ts.mesh = sm
		ts.material_override = wood_mat
		hand_root.add_child(ts)
		tip_spheres.append(ts)


func _place_segment(mi: MeshInstance3D, a: Vector3, b: Vector3) -> void:
	var d := b - a
	var length := d.length()
	if length < 1e-5:
		mi.visible = false
		return
	mi.visible = true
	mi.position = (a + b) * 0.5
	var up := d / length
	var ref := Vector3.RIGHT if abs(up.dot(Vector3.UP)) > 0.95 else Vector3.UP
	var x := up.cross(ref).normalized()
	var z := x.cross(up).normalized()
	mi.basis = Basis(x, up * length, z)


func _build_hud() -> void:
	var canvas := CanvasLayer.new()
	add_child(canvas)

	# Top-left HUD card
	badge_panel = PanelContainer.new()
	badge_panel.position = Vector2(24, 22)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.06, 0.08, 0.12, 0.84)
	sb.border_color = Color(0.22, 0.78, 0.56, 0.85)
	sb.set_border_width_all(2)
	sb.set_corner_radius_all(10)
	sb.content_margin_left = 16
	sb.content_margin_right = 16
	sb.content_margin_top = 12
	sb.content_margin_bottom = 12
	badge_panel.add_theme_stylebox_override("panel", sb)
	canvas.add_child(badge_panel)

	var vbox := VBoxContainer.new()
	badge_panel.add_child(vbox)

	lbl_title = Label.new()
	lbl_title.add_theme_font_size_override("font_size", 22)
	lbl_title.add_theme_color_override("font_color", Color(0.96, 0.97, 0.99))
	vbox.add_child(lbl_title)

	lbl_phase = Label.new()
	lbl_phase.add_theme_font_size_override("font_size", 15)
	lbl_phase.add_theme_color_override("font_color", Color(0.55, 0.88, 0.75))
	vbox.add_child(lbl_phase)

	lbl_metrics = Label.new()
	lbl_metrics.add_theme_font_size_override("font_size", 15)
	lbl_metrics.add_theme_color_override("font_color", Color(0.82, 0.86, 0.92))
	vbox.add_child(lbl_metrics)

	# Bottom-right overall benchmark card
	var bpanel := PanelContainer.new()
	bpanel.position = Vector2(720, 595)
	var bsb := StyleBoxFlat.new()
	bsb.bg_color = Color(0.06, 0.08, 0.12, 0.84)
	bsb.border_color = Color(0.32, 0.42, 0.58, 0.75)
	bsb.set_border_width_all(1)
	bsb.set_corner_radius_all(8)
	bsb.content_margin_left = 14
	bsb.content_margin_right = 14
	bsb.content_margin_top = 10
	bsb.content_margin_bottom = 10
	bpanel.add_theme_stylebox_override("panel", bsb)
	canvas.add_child(bpanel)

	lbl_bench = Label.new()
	lbl_bench.add_theme_font_size_override("font_size", 14)
	lbl_bench.add_theme_color_override("font_color", Color(0.88, 0.91, 0.96))
	bpanel.add_child(lbl_bench)


func _load_trajectories() -> void:
	var path := ProjectSettings.globalize_path("res://trajectories.json")
	if not FileAccess.file_exists(path):
		push_error("Missing trajectories.json")
		return
	var txt := FileAccess.get_file_as_string(path)
	data = JSON.parse_string(txt)
	clips = data.get("clips", [])
	var gd: Dictionary = data.get("plain_gd", {})
	var ind: Dictionary = data.get("intact_direct", {})
	var ned: Dictionary = data.get("intact_nedo", {})
	lbl_bench.text = (
		"48 Held-Out Scenes (CC0 Mannequin + 3D SDF Props)\n"
		+ "Plain GD (8):      %4.1f%% clean | %.2f cm SDF | %.2f cm clip\n" % [gd.get("clean_pct", 0), gd.get("tip_sdf_cm", 0), gd.get("clip_cm", 0)]
		+ "INTACT Direct (0): %4.1f%% clean | %.2f cm SDF | %.2f ms\n" % [ind.get("clean_pct", 0), ind.get("tip_sdf_cm", 0), ind.get("ms", 0)]
		+ "INTACT + NeDO (8): %4.1f%% clean | %.2f cm SDF | %.2f cm clip | %.1f KB" % [ned.get("clean_pct", 0), ned.get("tip_sdf_cm", 0), ned.get("clip_cm", 0), data.get("nedo_kb", 0)]
	)


func _apply_clip_time(cidx: int, t_sec: float) -> void:
	var clip: Dictionary = clips[cidx]
	var frames: Array = clip["frames"]
	var n_frames := frames.size()

	var u := clampf(t_sec / PLAY_SECONDS, 0.0, 1.0)
	var f_pos := u * float(n_frames - 1)
	var i0 := int(floor(f_pos))
	var i1 := mini(i0 + 1, n_frames - 1)
	var alpha := f_pos - float(i0)

	var f0: Dictionary = frames[i0]
	var f1: Dictionary = frames[i1]

	# Apply interpolated bone quaternions to Godot Skeleton3D
	if skel != null:
		var bq0: Dictionary = f0["bone_quats"]
		var bq1: Dictionary = f1["bone_quats"]
		for bname in bq0.keys():
			var bidx: int = bone_map.get(bname, -1)
			if bidx >= 0:
				var q := _q4(bq0[bname]).slerp(_q4(bq1[bname]), alpha)
				skel.set_bone_pose_rotation(bidx, q)

	# Update articulated 5-finger wooden hand
	var wp := _v3(f0["wrist_pos"]).lerp(_v3(f1["wrist_pos"]), alpha)
	var wq := _q4(f0["wrist_quat"]).slerp(_q4(f1["wrist_quat"]), alpha)
	var pc := _v3(f0["palm_center"]).lerp(_v3(f1["palm_center"]), alpha)
	palm_mesh.position = pc
	palm_mesh.basis = Basis(wq)

	var is_nedo: bool = clip.get("is_nedo", false)
	var obj_p := _v3(f0["obj_pos"]).lerp(_v3(f1["obj_pos"]), alpha)

	# Finger 0 = thumb, fingers 1..4 = index..pinky
	var chains0: Array = [f0["thumb"]] + f0["fingers"]
	var chains1: Array = [f1["thumb"]] + f1["fingers"]
	for fi in range(5):
		var p0 := _v3(chains0[fi][0]).lerp(_v3(chains1[fi][0]), alpha)
		var p1 := _v3(chains0[fi][1]).lerp(_v3(chains1[fi][1]), alpha)
		var p2 := _v3(chains0[fi][2]).lerp(_v3(chains1[fi][2]), alpha)

		_place_segment(seg_meshes[fi * 2], p0, p1)
		_place_segment(seg_meshes[fi * 2 + 1], p1, p2)
		joint_spheres[fi * 2].position = p0
		joint_spheres[fi * 2 + 1].position = p1
		tip_spheres[fi].position = p2

		# Highlight contact tips during grasp/lift phase
		if f_pos >= 11.5:
			tip_spheres[fi].material_override = tip_ok_mat if is_nedo else tip_bad_mat
		else:
			tip_spheres[fi].material_override = wood_mat

	# Update obstacle & active prop
	var oc := _v3(clip["obs_center"])
	var oh := _v3(clip["obs_half"])
	obs_node.position = oc
	(obs_node.mesh as BoxMesh).size = oh * 2.0

	var ptype: int = int(clip["prop_type"])
	for pi in range(prop_nodes.size()):
		prop_nodes[pi].visible = (pi == ptype)
	prop_nodes[ptype].position = obj_p

	# Update HUD
	var m: Dictionary = clip["metrics"]
	lbl_title.text = clip["title"]
	var phase_str := "PHASE 1: REACH OVER OBSTACLE"
	if f_pos >= 15.5:
		phase_str = "PHASE 3: NeDO-SOLVED LIFT" if is_nedo else "PHASE 3: FAILED LIFT"
	elif f_pos >= 11.5:
		phase_str = "PHASE 2: OPPOSING 5-FINGER GRASP"
	lbl_phase.text = phase_str
	lbl_phase.add_theme_color_override(
		"font_color",
		Color(0.28, 0.92, 0.62) if is_nedo else Color(0.98, 0.44, 0.38)
	)
	lbl_metrics.text = "Tip SDF: %.2f cm   |   Obstacle/Table Clip: %.2f cm   |   Opposing Dot: %+.2f   |   Palm Align: %.2f" % [
		m["tip_sdf_cm"], m["clip_cm"], m["opp_dot"], m["palm_align"]
	]
	var sb: StyleBoxFlat = badge_panel.get_theme_stylebox("panel")
	sb.border_color = Color(0.20, 0.85, 0.55, 0.9) if is_nedo else Color(0.95, 0.30, 0.25, 0.9)


func _process(delta: float) -> void:
	if clips.is_empty():
		return
	var dt := 1.0 / FPS
	_apply_clip_time(clip_idx, clip_time)
	clip_time += dt
	if clip_time >= PLAY_SECONDS + HOLD_SECONDS:
		clip_time = 0.0
		clip_idx += 1
		if clip_idx >= clips.size():
			get_tree().quit(0)
