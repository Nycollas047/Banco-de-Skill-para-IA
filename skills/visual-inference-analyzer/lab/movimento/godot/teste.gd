extends SceneTree
## Joga sozinho e confere: godot --headless -s teste.gd   (com --write-movie filme.avi grava o que fez). Escreve teste.json.

const PASSOS := [[0.0, "parar"], [1.0, "andar"], [5.0, "virar"], [7.0, "correr"], [10.0, "parar"], [11.2, "pular"], [15.4, "gesto0"], [17.6, "gesto1"],
	[18.8, "andar"], [20.0, "soltar"], [24.0, "levantar"], [26.0, "fim"]]

func _initialize() -> void:
	var mundo: Node3D = load("res://cena.tscn").instantiate()
	root.add_child(mundo)
	await process_frame
	var p = mundo.get_node("Personagem")
	var diario := []
	var t := 0.0
	var i := 0
	var fase := ""
	while fase != "fim":
		if i < PASSOS.size() and t >= PASSOS[i][0]:
			fase = PASSOS[i][1]
			i += 1
			match fase:
				"parar": p.comando = Vector2.ZERO
				"andar": p.comando = Vector2(0, 1); p.correndo = false
				"virar": p.comando = Vector2(1, 0)
				"correr": p.correndo = true
				"pular": p.fazer(p._papel("pular"))
				"gesto0": if p.gestos.size() > 0: p.fazer(p.gestos[0])
				"gesto1": if p.gestos.size() > 1: p.fazer(p.gestos[1])
				"soltar": p.comando = Vector2.ZERO; p.soltar(true, Vector3(0, 1.0, 1.5))
				"levantar": p.soltar(false)
		await physics_frame
		await process_frame
		t += 1.0 / Engine.physics_ticks_per_second
		var g := {}
		for n in ["pelvis", "head", "ball_l", "ball_r", "foot_l", "foot_r", "calf_l", "thigh_l", "calf_r", "thigh_r", "upperarm_l", "lowerarm_l"]:
			var q: Vector3 = p.onde_esta(n)
			g[n] = [q.x, q.y, q.z]
		diario.append({"t": t, "fase": fase, "anim": p.toca.current_animation, "vel": Vector2(p.velocity.x, p.velocity.z).length(), "onde": [p.global_position.x, p.global_position.y, p.global_position.z], "o": g})
	var f := FileAccess.open("res://teste.json", FileAccess.WRITE)
	f.store_string(JSON.stringify(diario))
	f.close()
	quit()
